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
inline constexpr uint16_t CALENDAR_VECTOR_HANDOFF = 5;
inline constexpr uint16_t CALENDAR_VECTOR_TO_CUBE = 6;
inline constexpr uint16_t CALENDAR_CUBE_TO_VECTOR = 7;
inline constexpr uint16_t CALENDAR_AIV1_FLAG_BASE = 16;
inline constexpr uint16_t CALENDAR_CUBE_BARRIER = 8;
inline constexpr uint16_t CALENDAR_VECTOR_BARRIER = 9;
inline constexpr uint16_t CALENDAR_CUBE_HANDOFF = 10;
inline constexpr uint16_t CALENDAR_SAME_TYPE_MODE = 0x01;
inline constexpr uint16_t CALENDAR_CLUSTER_PEERS_MODE = 0x21;

inline __aicore__ void percounter_signal_calendar_barrier(CalendarBarrierKind kind) {
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::VectorToMix) return;
    if (kind == CalendarBarrierKind::Mix) {
        wait_intra_block(PIPE_MTE1, CALENDAR_VECTOR_TO_CUBE);
        wait_intra_block(PIPE_MTE1, CALENDAR_VECTOR_TO_CUBE + CALENDAR_AIV1_FLAG_BASE);
        __builtin_cce_ffts_cross_core_sync(PIPE_MTE1, (CALENDAR_CUBE_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
        __builtin_cce_wait_flag_dev(PIPE_MTE1, CALENDAR_CUBE_BARRIER);
        __builtin_cce_ffts_cross_core_sync(PIPE_MTE1, (CALENDAR_CUBE_TO_VECTOR << 8) | CALENDAR_CLUSTER_PEERS_MODE);
        set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        return;
    }
    __builtin_cce_ffts_cross_core_sync(PIPE_FIX, (CALENDAR_CUBE_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
#else
    if (kind == CalendarBarrierKind::CubeToMix) return;
    if (kind == CalendarBarrierKind::Mix) set_intra_block(PIPE_S, CALENDAR_VECTOR_TO_CUBE);
    else __builtin_cce_ffts_cross_core_sync(PIPE_MTE3, (CALENDAR_VECTOR_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
#endif
#else
    (void)kind;
#endif
}

inline __aicore__ void percounter_wait_calendar_barrier(CalendarBarrierKind kind) {
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::VectorToMix) {
        __builtin_cce_wait_flag_dev(PIPE_S, CALENDAR_VECTOR_HANDOFF);
        return;
    }
    if (kind == CalendarBarrierKind::Mix) {
        wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        return;
    }
    __builtin_cce_wait_flag_dev(PIPE_S, CALENDAR_CUBE_BARRIER);
    if (kind == CalendarBarrierKind::CubeToMix)
        __builtin_cce_ffts_cross_core_sync(PIPE_FIX, (CALENDAR_CUBE_HANDOFF << 8) | CALENDAR_CLUSTER_PEERS_MODE);
#else
    if (kind == CalendarBarrierKind::CubeToMix) {
        __builtin_cce_wait_flag_dev(PIPE_S, CALENDAR_CUBE_HANDOFF);
    } else if (kind == CalendarBarrierKind::Mix) {
        __builtin_cce_wait_flag_dev(PIPE_S, CALENDAR_CUBE_TO_VECTOR);
    } else {
        __builtin_cce_wait_flag_dev(PIPE_S, CALENDAR_VECTOR_BARRIER);
        if (kind == CalendarBarrierKind::VectorToMix)
            __builtin_cce_ffts_cross_core_sync(PIPE_MTE3, (CALENDAR_VECTOR_HANDOFF << 8) | CALENDAR_CLUSTER_PEERS_MODE);
    }
#endif
#else
    (void)kind;
#endif
}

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
        const uint32_t leader = join->leader_lane & CALENDAR_JOIN_LANE_MASK;
        if (leader != cfg.cluster_lane) {
            const uint32_t token = base + join->arrive[leader];
            while (cfg.signal->release[leader] < token) {
            }
            return true;
        }
        for (uint32_t lane = 0; lane < 3; ++lane) {
            if ((join->leader_lane & CALENDAR_JOIN_RELEASE_ONLY) || lane == leader || !join->arrive[lane])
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
// 行内的分发地址是已对齐的日历偏移；低位单独编码硬屏障。
inline __aicore__ void prefetch_dispatch(const __gm__ uint8_t *binding, const __gm__ CalendarExecutionRow &row) {
    auto *line = const_cast<__gm__ uint8_t *>(binding + calendar_dispatch_offset(row.dispatch_and_barriers));
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(line), 0);
}
inline __aicore__ void prefetch_entry(MemberFunction function) {
    constexpr uint64_t window = 2048;
    __cce_scalar::preload(reinterpret_cast<const void *>(reinterpret_cast<uint64_t>(function) & ~(window - 1)), 1);
}
inline __aicore__ void prefetch_arguments(const __gm__ CalendarDispatch &dispatch) {
    const auto bounds = calendar_decode_argument_prefetch(dispatch.prefetch_word);
    auto *args = reinterpret_cast<__gm__ uint64_t *>(dispatch.args_address);
    for (uint32_t off = 0; off < bounds.argument_bytes; off += CALENDAR_PREFETCH_LINE_BYTES)
        dc_preload(args, off);
    auto *views = reinterpret_cast<__gm__ uint64_t *>(dispatch.args_address - bounds.tensor_distance);
    for (uint32_t off = 0; off < bounds.tensor_bytes; off += sizeof(simpler::hbg::Tensor))
        dc_preload(views, off);
}
inline __aicore__ bool execute_range(LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes,
                                     const __gm__ CalendarRange &range) {
    const auto *rows = calendar_table<CalendarExecutionRow>(image, bytes, range.rows_offset, range.row_count);
    if (!rows || range.binding_offset >= bytes || range.binding_offset % alignof(CalendarDispatch) ||
        !range_wait(cfg, image, bytes, range.entry_wait_offset, range.entry_wait_count))
        return false;
    const auto *binding = image + range.binding_offset;
    bool pending_mix_release = false;
    bool arguments_prefetched = false;
    MemberFunction successor_entry = nullptr;
    CalendarBarrierKind signaled_entry = CalendarBarrierKind::None;
    for (uint32_t i = 0; i < range.row_count; ++i) {
        const auto &row = rows[i];
        constexpr uint16_t input_flags = CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
        const __gm__ CalendarLocalJoin *join = nullptr;
        if (!(row.flags & CALENDAR_EXEC_ZERO_MIX_DELTA) && !(row.flags & input_flags) && row.mix_delta) {
            join = reinterpret_cast<const __gm__ CalendarLocalJoin *>(reinterpret_cast<const __gm__ uint8_t *>(&row) +
                                                                      row.mix_delta);
            if ((join->leader_lane & ~CALENDAR_JOIN_RELEASE_ONLY) >= 3)
                return false;
            if (!(join->leader_lane & CALENDAR_JOIN_RELEASE_ONLY) && join->leader_lane != cfg.cluster_lane)
                publish(&cfg.signal->arrive[cfg.cluster_lane], range.sequence_base + join->arrive[cfg.cluster_lane]);
        }
        const uint32_t tagged = row.dispatch_and_barriers;
        const auto &dispatch = *reinterpret_cast<const __gm__ CalendarDispatch *>(binding + calendar_dispatch_offset(tagged));
        const uint64_t done = dispatch.done_add_cmd;
        auto function = successor_entry;
        successor_entry = nullptr;
        if (!function) {
            function = resolve_member(static_cast<unsigned>(dispatch.kernel_entry - 1));
            if (row.flags & (CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE)) prefetch_entry(function);
        }
        auto *args = reinterpret_cast<__gm__ int64_t *>(dispatch.args_address);
        if (!args) return false;
        const auto *waits = (row.flags & CALENDAR_EXEC_INLINE_WAIT) ? &dispatch.inline_wait :
            reinterpret_cast<const __gm__ CalendarWait *>(binding + dispatch.waits_offset);
        if (!arguments_prefetched) prefetch_arguments(dispatch);
        arguments_prefetched = false;
        const auto *next = i + 1 < range.row_count ? rows + i + 1 : nullptr;
        if (next && (row.flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) && !(row.flags & CALENDAR_EXEC_COMPLETION_BARRIER)) {
            prefetch_dispatch(binding, *next);
            const auto off = calendar_dispatch_offset(next->dispatch_and_barriers);
            const auto &upcoming = *reinterpret_cast<const __gm__ CalendarDispatch *>(binding + off);
            successor_entry = resolve_member(static_cast<unsigned>(upcoming.kernel_entry - 1));
            prefetch_entry(successor_entry);
#ifdef __DAV_VEC__
            if (row.wait_count || row.mix_delta || pending_mix_release || (row.flags & CALENDAR_EXEC_SEPARATE_INPUT)) {
                prefetch_arguments(upcoming);
                arguments_prefetched = true;
            }
#endif
        }
#ifdef __DAV_CUBE__
        constexpr bool cube = true;
#else
        constexpr bool cube = false;
#endif
        if (row.flags & CALENDAR_EXEC_BARRIER_RECEIVE) {
            const auto entry = calendar_decode_barrier(tagged & CALENDAR_BARRIER_TAG_MASK, cube, true);
            if (signaled_entry == CalendarBarrierKind::None) percounter_signal_calendar_barrier(entry);
            percounter_wait_calendar_barrier(entry);
            signaled_entry = CalendarBarrierKind::None;
        }
        cfg.lane_context->local.block_idx = row.block_index;
        cfg.lane_context->local.block_num = row.block_count;
        bool ordered = false;
        if (!enter_member(cfg, row, join, waits, range.sequence_base, ordered))
            return false;
        if (row.flags & CALENDAR_EXEC_INPUT_OWNER)
            publish(&cfg.signal->release[cfg.cluster_lane], range.sequence_base + range.phase_row_offset + i + 1);
        if (pending_mix_release) {
            percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
            pending_mix_release = false;
        }
        if (!ordered) dsb(DSB_ALL);
        if (!cfg.start_cycle)
            cfg.start_cycle = get_sys_cnt();
#if LITE_TRACE
        if (cfg.result->count >= lite::max_rows)
            return false;
        auto &record = cfg.result->rows[cfg.result->count++];
        record.task = dispatch.profile_task_id;
        record.block = row.block_index;
        record.begin = get_sys_cnt();
#endif
        function(args);
#if LITE_TRACE
        record.end = get_sys_cnt();
#endif
        if (i + 1 == range.row_count) cfg.end_cycle = get_sys_cnt();
        dsb(DSB_DDR);
        const bool has_exit = row.flags & CALENDAR_EXEC_COMPLETION_BARRIER;
        const auto exit = calendar_decode_barrier((tagged >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK,
                                                  cube, false);
        // AIV 在发布计数前通知 AIC；仅靠硬屏障完成的行没有 DONE 写入。
        const bool early_signal = !cube && has_exit && exit == CalendarBarrierKind::Mix;
        if (early_signal) percounter_signal_calendar_barrier(exit);
        if (!(row.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)) notify_add(done);
        if (has_exit) {
            if (!early_signal) percounter_signal_calendar_barrier(exit);
            if (next) {
                prefetch_dispatch(binding, *next);
                const auto off = calendar_dispatch_offset(next->dispatch_and_barriers);
                const auto &upcoming = *reinterpret_cast<const __gm__ CalendarDispatch *>(binding + off);
                successor_entry = resolve_member(static_cast<unsigned>(upcoming.kernel_entry - 1));
                if (next->flags & (CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE)) prefetch_entry(successor_entry);
                prefetch_arguments(upcoming);
                arguments_prefetched = true;
                // Host 标记的 AIC，或无其他输入的 AIV，可在下一次发射前收取 MIX 放行。
                pending_mix_release = exit == CalendarBarrierKind::Mix &&
                    (cube ? (tagged & CALENDAR_CUBE_LATE_RELEASE) != 0 :
                     (!next->mix_delta && !next->wait_count && !(next->flags & CALENDAR_EXEC_SEPARATE_INPUT)));
            }
            if (!pending_mix_release) percounter_wait_calendar_barrier(exit);
        }
        if (next && (next->flags & CALENDAR_EXEC_BARRIER_RECEIVE)) {
            signaled_entry = calendar_decode_barrier(next->dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, cube, true);
            percounter_signal_calendar_barrier(signaled_entry);
        }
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
