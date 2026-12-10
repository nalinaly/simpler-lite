// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
// 维护工具：将热 PGO 的实际逐核排布交给 Simpler 主仓生成、绑定硬件日历。
#include "../src/records.h"
#include "calendar_image.h"
#include "calendar_plan.h"
#include "calendar_phases.h"
#include "scheduler/argument_metadata.h"
#include "host_build_graph/tensor.h"
#include <map>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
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

using WorkerRows = std::vector<std::vector<std::array<uint32_t, 2>>>;

CalendarPlan recorded_plan(const CalendarPhase &phase, const WorkerRows &workers) {
    constexpr uint32_t clusters = 32;
    using namespace calendar_detail;
    Shape shape{};
    require(workers.size() == 3 * clusters && describe(phase.tasks, clusters, {}, &shape), "PGO 任务形状不匹配");
    std::map<uint32_t, uint32_t> local;
    for (uint32_t i = 0; i < phase.task_ids.size(); ++i) local.emplace(phase.task_ids[i], i);
    CalendarPlan plan;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> joins;
    for (uint32_t worker = 0; worker < workers.size(); ++worker) {
        plan.indices.push_back(plan.rows.size());
        const auto lane = worker_lane(clusters, worker);
        uint32_t ordinal = 0;
        for (auto [outer, block] : workers[worker]) {
            const auto id = local.at(outer);
            const auto &task = phase.tasks[id];
            require(block < static_cast<uint32_t>(task.block_num), "PGO block 越界");
            ++ordinal;
            uint32_t join = CALENDAR_NO_JOIN;
            if (task.is_mix) {
                const auto [pos, inserted] = joins.emplace(std::make_pair(id, block), plan.joins.size());
                join = pos->second;
                if (inserted) plan.joins.push_back({{}, static_cast<uint32_t>(__builtin_ctz(task.active_mask))});
                plan.joins[join].arrive[lane] = ordinal;
            }
            plan.rows.push_back({percounter_order_entry(id, block, task.block_num), join, 0});
            const auto role = calendar_logical_role(task.active_mask, lane);
            plan.logical_row_by_packed.push_back(logical_row(shape.tasks[id], block, role));
        }
    }
    plan.indices.push_back(plan.rows.size());
    require(validate_calendar_layout(phase.tasks, clusters, shape, plan), "PGO 成员、角色或 MIX 同簇约束不匹配");
    require(range_calendar_detail::plan_calendar_waits(phase.tasks, plan.rows, plan.indices, plan.joins.size(),
                                                       plan.waits), "无法生成等待关系");
    return plan;
}

nb::dict export_plan(const WorkerRows &workers, const std::vector<std::vector<int>> &rows) {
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
        t.barrier_resources_available = true;  // 单个普通阶段，没有 Graph 嵌套。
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
    std::vector<CalendarPhase> phases;
    require(plan_calendar_phases(tasks, {}, &phases) && phases.size() == 1, "仅支持一个普通同步阶段");
    auto plan = std::make_shared<CalendarPlan>(recorded_plan(phases[0], workers));
    RangeCalendarImage calendar;
    require(
        build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 32, &calendar, nullptr),
        "无法生成单阶段硬件日历");
    PercounterLayout layout{};
    require(plan_layout(tasks.size(), blocks, &layout, 32, mix, {}, 0, 0,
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
    // 普通阶段的附加记录按 64 字节分配。清除结构和槽尾填充后再扫描符号重定位。
    for (const auto &patch : calendar.extras) {
        constexpr size_t used = offsetof(CalendarExecutionExtra, may_defer) + sizeof(CalendarExecutionExtra::may_defer);
        const size_t end = size_t{patch.offset} + CALENDAR_PREFETCH_LINE_BYTES;
        require(end <= calendar.bytes.size(), "附加记录越界");
        std::fill(calendar.bytes.begin() + patch.offset + used, calendar.bytes.begin() + end, std::byte{});
    }
    for (const auto &patch : calendar.dispatches) {
        constexpr size_t used = offsetof(CalendarDispatch, profile_task_id) + sizeof(CalendarDispatch::profile_task_id);
        auto base = calendar.bytes.begin() + patch.offset;
        std::fill(base + used, base + offsetof(CalendarDispatch, inline_wait), std::byte{});
    }
    memcpy(static_cast<char *>(storage) + offset, calendar.bytes.data(), calendar.bytes.size());
    nb::dict result;
    result["state"] = nb::bytes(static_cast<char *>(storage), bytes);
    result["notify_count"] = header.notify_slots_count;
    result["members"] = members;
    result["error_offset"] = offsetof(PercounterControl, lane_error);
    return result;
}
}  // namespace
nb::bytes tensor_descriptor(const std::string &name, uint64_t size, uint32_t origin, const std::vector<uint32_t> &shape,
                            const std::vector<uint32_t> &strides) {
    using simpler::hbg::Tensor;
    require(!shape.empty() && shape.size() <= MAX_TENSOR_DIMS && shape.size() == strides.size(),
            "张量阶数无效");
    int type = 0;
    while (type < static_cast<int>(DataType::DATA_TYPE_NUM) && name != get_dtype_name(static_cast<DataType>(type)))
        ++type;
    require(type < static_cast<int>(DataType::DATA_TYPE_NUM), "未知的张量类型");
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
