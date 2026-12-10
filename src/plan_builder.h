// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#pragma once
#include "model_plan.h"
#include "scheduler/calendar_abi.h"
#include "abi/tensor.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace lite::plan {
using namespace simpler::percounter;

enum Role : uint16_t { AIC, AIV0, AIV1 };
struct Row {
    uint32_t task;
    uint16_t block;
    Role role;
    uint16_t flags, wait_count;
    uint32_t mix; // 普通 MIX 为会合记录的日历偏移，协作等待行为其分工编号。
    uint32_t barriers{};
};
struct Address {
    AddressKind kind;
    uint32_t index, offset;
};
constexpr Address workspace(uint32_t offset) { return {AddressKind::Workspace, 0, offset}; }
constexpr Address input(uint32_t index, uint32_t offset = 0) { return {AddressKind::Input, index, offset}; }
constexpr Address notify(uint32_t slot, uint32_t alias = 0) { return {AddressKind::Notify, slot, alias}; }

inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

// 所有日历偏移均以 CalendarRangeHeader 为原点。张量和任务参数使用工作区偏移。
class Builder {
public:
    ModelPlan model;
    Builder(uint32_t image_bytes, uint32_t workspace_bytes, uint32_t stats, uint32_t error, uint32_t members,
            const PercounterControl &ctl, const CalendarRangeHeader &header)
        : control(ctl), calendar(header), bindings(ctl.task_count) {
        model.workspace_bytes = workspace_bytes;
        model.stats = stats;
        model.error = error;
        model.members = members;
        model.slots = header.notify_slots_count;
        model.image.resize(image_bytes);
        put(0, control);
        put(control.calendar_offset, calendar);
        for (uint32_t i = 0; i < model.slots; ++i)
            bind(control.calendar_offset + calendar.notify_slots_offset + i * sizeof(uint64_t), notify(i));
    }

    template <class T> void put(size_t pos, const T &value) {
        require(pos <= model.image.size() && sizeof(T) <= model.image.size() - pos, "日历字段越界");
        std::memcpy(model.image.data() + pos, &value, sizeof(T));
    }
    void bind(size_t pos, Address a) {
        put(pos, uint64_t{0});
        model.patches.push_back({static_cast<uint32_t>(pos), a.kind, a.index, a.offset});
    }
    void counter(uint32_t task, uint32_t slot, uint32_t target, uint32_t defer_mask,
                 std::array<uint64_t, 3> entries, uint32_t args, CalendarArgumentPrefetch prefetch) {
        const size_t pos = control.counters_offset + task * sizeof(PercounterCounter);
        PercounterCounter c{};
        c.completion_notify_target = target;
        c.calendar_defer_bit = defer_mask;
        c.prefetch = prefetch;
        std::copy(entries.begin(), entries.end(), c.function_addresses);
        put(pos, c);
        if (slot != UINT32_MAX) bind(pos + offsetof(PercounterCounter, completion_notify_address), notify(slot));
        bind(pos + offsetof(PercounterCounter, arguments_address), workspace(args));
    }
    void dispatch(uint32_t task, Role role, uint32_t offset, uint16_t blocks, uint32_t function, uint32_t args,
                  uint32_t done_slot, uint32_t waits, uint32_t extra, uint64_t prefetch) {
        auto &d = bindings.at(task).at(role);
        require(!d.blocks && blocks, "任务角色分发重复或为空");
        d = {offset, blocks};
        const size_t pos = control.calendar_offset + offset;
        put(pos, CalendarDispatch{function + uint64_t{1}, 0, 0, waits, extra, prefetch, task, {}});
        bind(pos + offsetof(CalendarDispatch, args_address), workspace(args));
        if (done_slot != UINT32_MAX) bind(pos + offsetof(CalendarDispatch, done_add_cmd), notify(done_slot, 8));
    }

    void completion_wait(uint32_t at, uint32_t slot, uint32_t producer, uint32_t target, uint32_t bit) {
        wait(at, slot, CALENDAR_WAIT_DEFER, (uint64_t{producer} << 32) | (bit << 24) | target);
    }
    void notify_wait(uint32_t at, uint32_t slot, uint32_t target) {
        wait(at, slot, CALENDAR_WAIT_NOTIFY, target);
    }
    void fused_wait(uint32_t at, uint32_t slot, uint32_t producers, uint32_t credits) {
        wait(at, slot, CALENDAR_WAIT_FUSED_FANIN, (uint64_t{producers} << 32) | credits);
    }
    void join(uint32_t at, CalendarLocalJoin j) { put(control.calendar_offset + at, j); }
    void extra(uint32_t at, CalendarExecutionExtra x) {
        const size_t pos = control.calendar_offset + at;
        put(pos, x);
    }

    template <size_t N> void range(uint32_t worker, CalendarRange r, const Row (&rows)[N]) {
        require(worker < calendar.worker_count && next_range < calendar.range_count, "核日历区间越界");
        const size_t base = control.calendar_offset;
        require(r.flags == CALENDAR_RANGE_PLAIN_CALLS, "仅支持普通同步调用区间");
        r.row_count = N;
        const size_t at = base + calendar.range_offset + next_range * sizeof(r);
        put(at, r);
        std::fill(model.image.begin() + at + offsetof(CalendarRange, flags) + sizeof(r.flags),
                  model.image.begin() + at + sizeof(r), 0);
        require(worker + 1 >= next_worker, "物理核顺序错误");
        while (next_worker <= worker)
            put(base + calendar.worker_index_offset + 4 * next_worker++, next_range);
        ++next_range;
        for (size_t i = 0; i < N; ++i) {
            const Row &s = rows[i];
            constexpr uint16_t supported = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER |
                                           CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_PACED_WAIT |
                                           CALENDAR_EXEC_INLINE_WAIT | CALENDAR_EXEC_ZERO_MIX_DELTA |
                                           CALENDAR_EXEC_PREFETCH_SUCCESSOR | CALENDAR_EXEC_BARRIER_RECEIVE |
                                           CALENDAR_EXEC_COMPLETION_BARRIER | CALENDAR_EXEC_BARRIER_ONLY_COMPLETION | CALENDAR_EXEC_SINK;
            require(!(s.flags & ~supported), "当前独立 C2A 调度器无法执行此行标志");
            const auto &d = bindings.at(s.task).at(s.role);
            require(s.block < d.blocks && d.offset >= r.binding_offset, "无效的核内任务或 block");
            const uint32_t pos = r.rows_offset + i * sizeof(CalendarExecutionRow);
            uint32_t delta = s.mix;
            if (delta &&
                !(s.flags & (CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER))) {
                require(delta >= pos, "MIX 会合偏移错误");
                delta -= pos;
            }
            put(base + pos, CalendarExecutionRow{(d.offset - r.binding_offset) | s.barriers, delta, s.block, d.blocks,
                                                 s.wait_count, static_cast<uint16_t>(s.flags | s.role)});
        }
    }
    void view(uint32_t at, Address addr, DataType type, uint64_t bytes, uint64_t origin,
              std::initializer_list<uint32_t> shape, std::initializer_list<uint32_t> strides) {
        require(shape.size() && shape.size() <= MAX_TENSOR_DIMS && shape.size() == strides.size(),
                "张量秩无效");
        simpler::hbg::Tensor t;
        std::memset(static_cast<void *>(&t), 0, sizeof(t));
        t.owner_task_id = UINT64_MAX;
        t.buffer.size = bytes;
        t.dtype = type;
        t.ndims = shape.size();
        t.start_offset = origin;
        t.address_space = AddressSpace::DEVICE;
        t.is_contiguous = true;
        t.extent_elem_cache = 1;
        std::copy(shape.begin(), shape.end(), t.shapes);
        std::copy(strides.begin(), strides.end(), t.strides);
        uint64_t contiguous = 1;
        for (size_t i = t.ndims; i--;) {
            require(t.shapes[i] && t.strides[i], "张量维度或步长为零");
            if (t.shapes[i] > 1 && t.strides[i] != contiguous)
                t.is_contiguous = false;
            t.extent_elem_cache += uint64_t(t.shapes[i] - 1) * t.strides[i];
            contiguous *= t.shapes[i];
        }
        put(at, t);
        bind(at, addr);
    }
    void arguments(uint32_t at, std::initializer_list<uint32_t> views,
                   std::initializer_list<uint64_t> scalars) {
        require(views.size() + scalars.size() <= 48, "任务参数过多");
        for (auto v : views) {
            bind(at, workspace(v));
            at += 8;
        }
        for (auto v : scalars) {
            put(at, v);
            at += 8;
        }
    }
    ModelPlan finish() {
        require(next_range == calendar.range_count, "核日历区间数量错误");
        while (next_worker <= calendar.worker_count)
            put(control.calendar_offset + calendar.worker_index_offset + 4 * next_worker++, next_range);
        return std::move(model);
    }

private:
    struct Binding {
        uint32_t offset{};
        uint16_t blocks{};
    };
    PercounterControl control;
    CalendarRangeHeader calendar;
    std::vector<std::array<Binding, 3>> bindings;
    uint32_t next_range{}, next_worker{};
    void wait(uint32_t offset, uint32_t slot, uint32_t tag, uint64_t target) {
        size_t at = control.calendar_offset + offset;
        put(at, CalendarWait{0, target});
        bind(at, notify(slot, tag));
    }
};
} // namespace lite::plan
