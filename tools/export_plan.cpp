// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
// 构建机专用。取出本进程实际训练的计划并调用上游日历生成器。
#include "../src/records.h"
#include "device_runner.h"
#include "chip_worker.h"
#include "state.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace nb = nanobind;
using namespace simpler::percounter;

namespace {
void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

// 三种引用中，函数编号由核内分发解析；通知和参数的符号引用由打包器转为重定位表。
constexpr uint64_t notify_symbol = 0x4000000000000000ULL;
constexpr uint64_t argument_symbol = 0x5000000000000000ULL;

nb::dict export_plan(ChipWorker &chip, int callable, const std::vector<std::vector<int>> &rows) {
    auto *runner = static_cast<DeviceRunner *>(chip.credit_entries().ctx);
    require(runner != nullptr, "导出必须在训练 Worker 关闭前执行");
    auto cache = std::static_pointer_cast<CalendarCache>(
        runner->acquire_callable_calendar_cache(callable, make_calendar_cache));
    require(cache != nullptr, "找不到 callable 的日历缓存");
    std::shared_ptr<const CalendarPlan> plan;
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        require(cache->plans.size() == 1, "需要在独立 Worker 中只训练一个规格");
        plan = cache->plans.begin()->second;
    }
    require(!rows.empty(), "缺少原 MPMD 任务");
    std::vector<TaskInput> tasks(rows.back().at(0) + 1);
    for (auto &task : tasks) task.inline_completed = true;
    uint32_t mix = 0, blocks = 0, members = 0;
    for (const auto &row : rows) {
        auto &t = tasks.at(row.at(0));
        require(row.size() >= 8 && t.inline_completed, "重复或无效的任务");
        t.inline_completed = false;
        t.block_num = row[4];
        t.sync_start = row[5];
        for (int role = 0; role < 3; ++role)
            if (row[1 + role] >= 0) t.active_mask |= 1U << role;
        t.subtask_count = __builtin_popcount(t.active_mask);
        t.is_mix = t.subtask_count > 1;
        t.core_type_index = (t.active_mask & 1) ? 0 : 1;
        t.fanin_count = static_cast<int>(row.size()) - 8;
        t.fanin_ids = t.fanin_count ? row.data() + 8 : nullptr;
        mix += t.is_mix;
        members += t.block_num * t.subtask_count;
    }
    for (const auto &t : tasks) blocks += t.block_num;
    require(plan->logical_row_by_packed.size() == members, "热计划与原任务集合不匹配");
    std::vector<CalendarPhase> phases;
    require(plan_calendar_phases(tasks, {}, &phases) && phases.size() == 1, "仅支持一个普通同步阶段");
    RangeCalendarImage calendar;
    require(
        build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 32, &calendar, nullptr, false),
        "无法生成无 DMB 日历");
    require(!calendar.peer_endpoints_offset && !calendar.peer_fanouts_offset, "日历仍含 peer DMB 端点");
    PercounterLayout layout{};
    require(plan_layout(tasks.size(), blocks, &layout, 32, mix, {}, members, 0,
                        calendar.uses_cluster_input_share),
            "状态布局无效");
    const size_t offset = (layout.total_size + 127) & ~size_t(127);
    const size_t bytes = offset + calendar.bytes.size();
    void *storage = nullptr;
    if (posix_memalign(&storage, 128, bytes)) throw std::bad_alloc();
    std::unique_ptr<void, decltype(&free)> owner(storage, free);
    memset(storage, 0, bytes);
    require(build_tables(tasks, layout, storage, {0, tasks.size(), 0, 0}, {}), "无法构造调度表");
    auto *ctl = region_at<PercounterControl>(storage, layout.control_offset);
    require(layout.control_offset == 0, "控制区布局不匹配");
    ctl->cluster_count = 32;
    ctl->aiv_per_cluster = 2;
    ctl->calendar_offset = offset;
    ctl->image_bytes = bytes;
    ctl->async_run_epoch = 1;
    auto *counters = region_at<PercounterCounter>(storage, layout.counters_offset);
    for (const auto &row : rows) {
        auto &c = counters[row[0]];
        c.arguments_address = argument_symbol + row[0];
        c.prefetch = calendar_argument_prefetch(row[6], row[7], row[6] * sizeof(simpler::hbg::Tensor));
        for (unsigned role = 0; role < 3; ++role)
            c.function_addresses[role] = row[role + 1] < 0 ? 0 : row[role + 1] + 1;
    }
    auto header = calendar.load<CalendarRangeHeader>(0);
    std::vector<uint64_t> leases;
    for (uint32_t i = 0; i < header.notify_slots_count; ++i) leases.push_back(notify_symbol + 32 * i);
    require(bind_range_calendar(calendar, 0, layout, storage, leases), "绑定模板失败");
    memcpy(static_cast<char *>(storage) + offset, calendar.bytes.data(), calendar.bytes.size());
    nb::dict result;
    result["state"] = nb::bytes(static_cast<char *>(storage), bytes);
    result["notify_count"] = header.notify_slots_count;
    result["members"] = members;
    result["error_offset"] = offsetof(PercounterControl, lane_error);
    return result;
}
}  // namespace
nb::bytes tensor_descriptor(int type, uint64_t size, uint32_t origin, const std::vector<uint32_t> &shape,
                            const std::vector<uint32_t> &strides) {
    using simpler::hbg::Tensor;
    require(!shape.empty() && shape.size() <= MAX_TENSOR_DIMS && shape.size() == strides.size(),
            "张量阶数无效");
    Tensor t;
    // 归档序列化整个描述符，先确定填充区和非活动维度的值。
    std::memset(static_cast<void *>(&t), 0, sizeof(t));
    t.init_external(nullptr, size, shape.data(), shape.size(), static_cast<DataType>(type), 0);
    t.start_offset = origin;
    t.extent_elem_cache = 1;
    t.is_contiguous = true;
    uint64_t stride = 1;
    for (size_t k = shape.size(); k-- > 0;) {
        require(shape[k] && strides[k], "视图形状或步长无效");
        t.strides[k] = strides[k];
        if (shape[k] > 1 && stride != strides[k]) t.is_contiguous = false;
        t.extent_elem_cache += uint64_t(shape[k] - 1) * strides[k];
        stride *= shape[k];
    }
    require((origin + t.extent_elem_cache) * get_element_size(t.dtype) <= size, "张量视图越界");
    static_assert(sizeof(Tensor) == 128 && offsetof(Tensor, buffer) == 0 &&
                  offsetof(PTOBufferHandle, addr) == 0);
    return nb::bytes(reinterpret_cast<const char *>(&t), sizeof(t));
}
NB_MODULE(_lite_export, m) {
    m.def("export_plan", &export_plan);
    m.def("tensor_descriptor", &tensor_descriptor);
    m.attr("lane_result_size") = sizeof(lite::LaneResult);
}
