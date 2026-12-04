/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include "calendar_wait.h"
#include "abi/tensor.h"

namespace simpler::percounter {
template <class T>
inline __aicore__ const __gm__ T *calendar_table(const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset,
                                                 uint64_t count) {
    if (offset < sizeof(CalendarRangeHeader) || offset % alignof(T) || offset > bytes ||
        count > (bytes - offset) / sizeof(T))
        return nullptr;
    return reinterpret_cast<const __gm__ T *>(image + offset);
}
inline __aicore__ bool range_wait(const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset,
                                  uint32_t count) {
    if (!count)
        return true;
    const auto *waits = calendar_table<CalendarWait>(image, bytes, offset, count);
    if (!waits || !wait_list(cfg, waits, count))
        return false;
    dsb(DSB_ALL);
    return true;
}
inline __aicore__ bool enter_member(const LaneConfig &cfg, const __gm__ CalendarExecutionRow &row,
                                    const __gm__ CalendarLocalJoin *join, const __gm__ CalendarWait *waits,
                                    uint32_t base, bool &ordered) {
    const uint32_t flags = row.flags, count = row.wait_count, blocks = row.block_count;
    const bool fanin = flags & CALENDAR_EXEC_FANIN;
    if (flags & CALENDAR_EXEC_INPUT_FOLLOWER)
        return !count && follow_input(cfg, waits[0], base + row.mix_delta, fanin);
    if (fanin)
        return wait_fanin(cfg, waits, row.mix_delta, count, retry_cycles(cfg, blocks, count != 0));

    if (join) {
        const uint32_t leader = join->leader_lane;
        if (leader != cfg.cluster_lane) {
            const uint32_t token = base + join->arrive[leader];
            while (cfg.signal->release[leader] < token) {
            }
            return true;
        }
        for (uint32_t lane = 0; lane < 3; ++lane) {
            if (lane == leader || !join->arrive[lane])
                continue;
            const uint32_t token = base + join->arrive[lane];
            while (cfg.signal->arrive[lane] < token) {
            }
        }
    }
    const uint32_t retry = count == 1 && !(flags & CALENDAR_EXEC_SYNC_START) ? retry_cycles(cfg, blocks, true) : 0;
    if (!wait_list(cfg, waits, count, retry, flags & CALENDAR_EXEC_PACED_WAIT))
        return false;
    if (join) {
        publish(&cfg.signal->release[cfg.cluster_lane], base + join->arrive[cfg.cluster_lane]);
        ordered = true;
    }
    return true;
}
inline __aicore__ bool execute_range(LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes,
                                     const __gm__ CalendarRange &range) {
    const auto *rows = calendar_table<CalendarExecutionRow>(image, bytes, range.rows_offset, range.row_count);
    if (!rows || range.binding_offset >= bytes || range.binding_offset % alignof(CalendarDispatch) ||
        !range_wait(cfg, image, bytes, range.entry_wait_offset, range.entry_wait_count))
        return false;
    const auto *binding = image + range.binding_offset;
    for (uint32_t i = 0; i < range.row_count; ++i) {
        const auto &row = rows[i];
        constexpr uint16_t input_flags = CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
        const __gm__ CalendarLocalJoin *join = nullptr;
        if (row.mix_delta && !(row.flags & input_flags)) {
            join = reinterpret_cast<const __gm__ CalendarLocalJoin *>(reinterpret_cast<const __gm__ uint8_t *>(&row) +
                                                                      row.mix_delta);
            if (join->leader_lane >= 3)
                return false;
            if (join->leader_lane != cfg.cluster_lane)
                publish(&cfg.signal->arrive[cfg.cluster_lane], range.sequence_base + join->arrive[cfg.cluster_lane]);
        }
        const auto &dispatch =
            *reinterpret_cast<const __gm__ volatile CalendarDispatch *>(binding + row.dispatch_offset);
        const uint64_t done = dispatch.done_add_cmd, function = dispatch.kernel_entry;
        auto *args = reinterpret_cast<__gm__ int64_t *>(dispatch.args_address);
        if (!function || !args)
            return false;
        const auto *waits = reinterpret_cast<const __gm__ CalendarWait *>(binding + dispatch.waits_offset);
        const auto &extra = *reinterpret_cast<const __gm__ CalendarExecutionExtra *>(binding + dispatch.extra_offset);
        for (uint32_t off = 0; off < extra.prefetch.argument_bytes; off += CALENDAR_PREFETCH_LINE_BYTES)
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(args), off);
        auto *views =
            reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(args) - extra.prefetch.tensor_distance);
        for (uint32_t off = 0; off < extra.prefetch.tensor_bytes; off += sizeof(simpler::hbg::Tensor))
            dc_preload(views, off);
        cfg.lane_context->local.block_idx = row.block_index;
        cfg.lane_context->local.block_num = row.block_count;
        bool ordered = false;
        if (!enter_member(cfg, row, join, waits, range.sequence_base, ordered))
            return false;
        if (row.flags & CALENDAR_EXEC_INPUT_OWNER)
            publish(&cfg.signal->release[cfg.cluster_lane], range.sequence_base + range.phase_row_offset + i + 1);
        if (!ordered)
            dsb(DSB_ALL);
        if (!cfg.start_cycle)
            cfg.start_cycle = get_sys_cnt();
#if LITE_TRACE
        if (cfg.result->count >= lite::max_rows)
            return false;
        auto &record = cfg.result->rows[cfg.result->count++];
        record.task = extra.task_id;
        record.block = row.block_index;
        record.begin = get_sys_cnt();
#endif
        run_member(static_cast<unsigned>(function - 1), args);
#if LITE_TRACE
        record.end = get_sys_cnt();
#endif
        cfg.end_cycle = get_sys_cnt();
        dsb(DSB_DDR);
        notify_add(done);
    }
    if (!range_wait(cfg, image, bytes, range.exit_wait_offset, range.exit_wait_count))
        return false;
    notify_add(range.tail_add_cmd);
    return true;
}
// 每个物理核只消费训练时分给自己的连续区间。
inline __aicore__ bool percounter_calendar_loop(LaneConfig &cfg, uint32_t worker) {
    const uint64_t offset = cfg.control->calendar_offset, total = cfg.control->image_bytes;
    if (offset < sizeof(PercounterControl) || offset > total || total - offset < sizeof(CalendarRangeHeader))
        return false;
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(cfg.control) + offset;
    const auto &calendar = *reinterpret_cast<const __gm__ CalendarRangeHeader *>(image);
    const uint64_t bytes = total - offset;
    const auto *indices =
        calendar_table<uint32_t>(image, bytes, calendar.worker_index_offset, uint64_t{lite::workers} + 1);
    const auto *ranges = calendar_table<CalendarRange>(image, bytes, calendar.range_offset, calendar.range_count);
    if (calendar.worker_count != lite::workers || !indices || !ranges)
        return false;
    const uint32_t begin = indices[worker], end = indices[worker + 1];
    if (begin > end || end > calendar.range_count)
        return false;
    for (uint32_t i = begin; i < end; ++i)
        if (!execute_range(cfg, image, bytes, ranges[i]))
            return false;
    return true;
}
} // namespace simpler::percounter
