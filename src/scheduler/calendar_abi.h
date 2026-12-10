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
#include <cstddef>
#include <cstdint>

// PGO 导出格式。Host 和 A5 使用同一个结构布局，控制区保留原归档字段位置。
namespace simpler::percounter {
inline constexpr uint32_t CALENDAR_COUNT_MASK = 0x00ff'ffff;

inline constexpr uint32_t CALENDAR_JOIN_LANE_MASK = 3;
inline constexpr uint32_t CALENDAR_JOIN_RELEASE_ONLY = 1U << 31;

struct CalendarLocalJoin {
    uint32_t arrive[3];    // One-based ordinal on the corresponding cluster lane, zero if absent.
    uint32_t leader_lane;  // Lane ordinal and optional release-only flag.
};

enum class CalendarBarrierKind : uint32_t { None, Cube, Vector, Mix, CubeToMix, VectorToMix };

inline constexpr bool calendar_barrier_participant(CalendarBarrierKind kind, bool cube) {
    return kind == CalendarBarrierKind::Mix || kind == CalendarBarrierKind::CubeToMix ||
           kind == CalendarBarrierKind::VectorToMix ||
           kind == (cube ? CalendarBarrierKind::Cube : CalendarBarrierKind::Vector);
}

// Per-core ranges reference shared logical rows and per-invocation bindings.
struct CalendarRangeHeader {
    uint32_t worker_count;
    uint32_t worker_index_offset;
    uint32_t range_offset;
    uint32_t range_count;
    uint32_t patch_offset;
    uint32_t sample_index_offset;
    uint32_t notify_slots_offset;
    uint32_t notify_slots_count;
    uint32_t barrier_kinds_offset{0};  // Barrier operations in DAG order, including cross-group handoffs.
    uint32_t barrier_count{0};
    uint32_t has_deferred_tasks{0};
};

struct alignas(32) CalendarRange {
    uint32_t rows_offset;
    uint32_t row_count;
    uint32_t binding_offset;
    uint32_t entry_wait_offset;
    uint32_t entry_wait_count;
    uint32_t sequence_base;
    uint64_t tail_add_cmd;
    uint32_t exit_wait_offset;
    uint32_t exit_wait_count;
    uint32_t graph_shell_id;
    uint32_t phase_row_offset;  // Rows on this worker before this range, within this phase.
    uint32_t pmu_offset;        // Optional, per invocation, one cell per packed row.
    uint32_t flags;
};

inline constexpr uint32_t CALENDAR_RANGE_PLAIN_CALLS = 1U << 0;

enum : uint16_t {
    CALENDAR_EXEC_ROLE_MASK = 3,
    CALENDAR_EXEC_SYNC_START = 1 << 2,
    CALENDAR_EXEC_BARRIER_ONLY_COMPLETION = 1 << 3,  // Host proved this producer publishes no DONE credit.
    CALENDAR_EXEC_CONTROL = 1 << 4,
    CALENDAR_EXEC_SINK = 1 << 5,
    CALENDAR_EXEC_PREDICATE = 1 << 6,
    CALENDAR_EXEC_FANIN = 1 << 7,
    CALENDAR_EXEC_INPUT_OWNER = 1 << 8,
    CALENDAR_EXEC_INPUT_FOLLOWER = 1 << 9,
    CALENDAR_EXEC_INLINE_WAIT = 1 << 10,  // The sole wait is stored in this row's dispatch.
    // Next row on this worker is an unconditional call with sync-start or barrier receive.
    // Within a range it can be prefetched. Only a nonzero entry-barrier tag requests a signal.
    CALENDAR_EXEC_PREFETCH_SUCCESSOR = 1 << 11,
    CALENDAR_EXEC_ZERO_MIX_DELTA = 1 << 12,
    CALENDAR_EXEC_PACED_WAIT = 1 << 13,
    CALENDAR_EXEC_BARRIER_RECEIVE = 1 << 14,  // MIX entry on receiving lanes. Handoffs omit task timing.
    CALENDAR_EXEC_COMPLETION_BARRIER = 1 << 15,
};

inline constexpr uint16_t CALENDAR_EXEC_SEPARATE_INPUT =
    CALENDAR_EXEC_BARRIER_RECEIVE | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_FANIN;

struct alignas(16) CalendarExecutionRow {
    uint32_t dispatch_and_barriers;  // The aligned binding offset also carries the barrier kinds and release flag.
    uint32_t mix_delta;              // Join delta, helper begin, or a follower's input owner ordinal.
    uint16_t block_index;
    uint16_t block_count;
    uint16_t wait_count;
    uint16_t flags;
};

inline constexpr uint32_t CALENDAR_PREFETCH_LINE_BYTES = 64;

struct CalendarArgumentPrefetch {
    uint32_t tensor_distance;  // Backward byte offset from the argument vector to the first descriptor.
    uint16_t argument_bytes;
    uint16_t tensor_bytes;
};

inline constexpr uint64_t calendar_argument_prefetch_word(CalendarArgumentPrefetch prefetch) {
    return uint64_t{prefetch.tensor_distance} | (uint64_t{prefetch.argument_bytes} << 32) |
           (uint64_t{prefetch.tensor_bytes} << 48);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr CalendarArgumentPrefetch calendar_decode_argument_prefetch(uint64_t word) {
    return {static_cast<uint32_t>(word), static_cast<uint16_t>(word >> 32), static_cast<uint16_t>(word >> 48)};
}

struct alignas(16) CalendarWait {
    uint64_t read_cmd;
    uint64_t target;
};

struct alignas(CALENDAR_PREFETCH_LINE_BYTES) CalendarDispatch {
    uint64_t kernel_entry;
    uint64_t args_address;
    uint64_t done_add_cmd;
    uint32_t waits_offset;
    uint32_t extra_offset;
    uint64_t prefetch_word{0};
    uint32_t profile_task_id{0};  // Keep the L2 task identity on the binding cache line.
    CalendarWait inline_wait{};
};

static_assert(offsetof(CalendarDispatch, inline_wait) == 48);

inline constexpr uint32_t CALENDAR_BARRIER_TAG_MASK = 3;
inline constexpr uint32_t CALENDAR_BARRIER_EXIT_SHIFT = 2;
// A MIX producer has a same-range successor whose only pending input is this release.
inline constexpr uint32_t CALENDAR_CUBE_LATE_RELEASE = 1U << 4;
inline constexpr uint32_t CALENDAR_DISPATCH_OFFSET_MASK = ~(static_cast<uint32_t>(alignof(CalendarDispatch)) - 1);
static_assert((CALENDAR_DISPATCH_OFFSET_MASK & CALENDAR_CUBE_LATE_RELEASE) == 0);

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr uint32_t calendar_dispatch_offset(uint32_t packed) {
    return packed & CALENDAR_DISPATCH_OFFSET_MASK;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr CalendarBarrierKind calendar_decode_barrier(uint32_t tag, bool cube, bool entry) {
    if (tag == 1) return CalendarBarrierKind::Mix;
    if (tag == 2) return cube ? CalendarBarrierKind::Cube : CalendarBarrierKind::Vector;
    if (tag == 3) return cube == entry ? CalendarBarrierKind::VectorToMix : CalendarBarrierKind::CubeToMix;
    return CalendarBarrierKind::None;
}

struct CalendarExecutionExtra {
    uint32_t task_id;
    uint32_t local_task_id;
    int32_t shell_task_id;
    int32_t timing_slot{-1};
    uint64_t shell_add_cmd;
    uint64_t predicate_address;
    uint32_t barrier_defer_wait_offset{0};
    uint32_t barrier_defer_wait_count{0};
    uint32_t may_defer{0};
};

enum : uint64_t {
    CALENDAR_WAIT_FUSED_FANIN = 0,
    CALENDAR_WAIT_NOTIFY = 1,
    CALENDAR_WAIT_GM_TARGET = 2,
    CALENDAR_WAIT_DEFER = 3,
    CALENDAR_WAIT_TAG_MASK = 3,
};

inline constexpr uint32_t CALENDAR_FANIN_TASKS_PER_LANE = 4;
inline constexpr uint32_t CALENDAR_FUSED_FANIN_MAX_PRODUCERS = 4;

inline constexpr uint32_t CALENDAR_FOLLOWER_DONE_INTERVAL = 64;
inline constexpr uint32_t CALENDAR_FOLLOWER_FANIN_INTERVAL = 2 * CALENDAR_FOLLOWER_DONE_INTERVAL;

struct alignas(128) PercounterCounter {
    uint64_t completion_notify_address;
    uint64_t calendar_defer_head;
    uint32_t completion_notify_target;
    uint32_t calendar_defer_bit;
    uint64_t function_addresses[3];
    uint64_t arguments_address;
    uint64_t predicate_address;
    CalendarArgumentPrefetch prefetch;
    uint64_t calendar_barrier_defer_pending;
    uint64_t calendar_barrier_sim_arrived;
    uint64_t calendar_barrier_sim_entered;
};
static_assert(sizeof(PercounterCounter) == 128);

struct alignas(128) PercounterControl {
    uint64_t task_count;
    // Top-level sinks: the tasks no task in the table consumes. Every task
    // reaches one along consumer edges, so their completion covers the graph.
    uint64_t sink_count;
    uint64_t sinks_offset;
    uint64_t mix_task_count;
    uint64_t max_sync_blocks[3];
    uint64_t table_task_count;
    uint64_t graph_invocation_count;
    uint64_t graph_invocations_offset;
    uint64_t graph_prepare_offset;
    uint64_t requires_mix_init;
    uint64_t counters_offset;
    uint64_t cluster_count;
    uint64_t aiv_per_cluster;
    uint64_t lane_error;
    uint64_t graph_storage_address;
    uint64_t graph_storage_count;
    uint64_t callable_addresses_address;
    uint64_t callable_addresses_count;
    uint64_t calendar_offset;
    uint64_t args_dump_offset;
    uint64_t image_bytes;
    // One deferred-completion registration scratch per physical lane. The condition
    // cap is one record's, and the epoch is what tells a record of this run
    // from one the retained storage still held.
    uint64_t async_groups_offset;
    uint64_t async_entries_offset;
    // One shared GM submission guard per SDMA channel group.
    uint64_t sdma_guards_offset;
    uint64_t async_run_epoch;
    uint64_t async_completions_offset;
    uint64_t async_completion_capacity;
    uint64_t scheduler_timeout_cycles;
    uint64_t profiling_level;
    uint64_t profiling_address;
    uint64_t profiling_bytes;
    uint64_t profile_buffers_offset;
    uint64_t graph_profiles_offset;
    uint64_t lane_error_claim;
    uint64_t lane_error_task;
    uint64_t lane_error_detail;
    uint64_t urma_offset;
    uint32_t urma_count, urma_pad;

    // The host arms a cold PGO sample; the platform's final callback commits its epoch.
    // This cache line occupies padding before the shared AICore counters.
    alignas(64) uint64_t calendar_sample_epoch;
    uint64_t calendar_sample_completed_epoch;

    // Allocation precedes the corresponding block's completed publication.
    // Both counters are monotone; equality after all blocks ran permits exit.
    alignas(128) uint64_t async_registered;
    uint64_t async_settled;
    uint64_t aicpu_profile_offset;
    uint64_t task_timing_offset;  // Optional task-timing tail with one private row per lane.
    uint64_t calendar_indices_address;
    uint64_t calendar_ranges_address;
    uint64_t calendar_epoch_address;
    // The host upload clears these before either processor starts, including on replay.
    alignas(64) uint32_t rejected_exit[108];
};
static_assert(offsetof(PercounterControl, calendar_offset) == 160 && offsetof(PercounterControl, lane_error) == 120);
static_assert(sizeof(CalendarRangeHeader) == 44 && sizeof(CalendarRange) == 64);
static_assert(sizeof(CalendarExecutionRow) == 16 && sizeof(CalendarDispatch) == 64);
static_assert(sizeof(CalendarExecutionExtra) == 48 && sizeof(CalendarWait) == 16 && sizeof(CalendarLocalJoin) == 16);
} // namespace simpler::percounter
