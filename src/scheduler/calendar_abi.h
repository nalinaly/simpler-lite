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
inline constexpr uint32_t CALENDAR_COUNT_MASK = 0x00ffffff;
struct CalendarLocalJoin {
    uint32_t arrive[3];  // One-based ordinal on the corresponding cluster lane, zero if absent.
    uint32_t leader_lane;
};

// The producer writes the first line and the defer resolver writes the second.
struct CalendarRangeHeader {
    uint32_t worker_count;
    uint32_t worker_index_offset;
    uint32_t range_offset;
    uint32_t range_count;
    uint32_t patch_offset;
    uint32_t sample_index_offset;
    uint32_t notify_slots_offset;
    uint32_t notify_slots_count;
    uint32_t peer_endpoints_offset{0};  // One binding per logical worker when a peer edge exists.
    uint32_t peer_fanouts_offset{0};    // List of distinct SPMD multicast destination sets.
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
};

enum : uint16_t {
    CALENDAR_EXEC_ROLE_MASK = 3,
    CALENDAR_EXEC_SYNC_START = 1 << 2,
    CALENDAR_EXEC_SPMD_DEFER_ONLY = 1 << 3,
    CALENDAR_EXEC_CONTROL = 1 << 4,
    CALENDAR_EXEC_SINK = 1 << 5,
    CALENDAR_EXEC_PREDICATE = 1 << 6,
    CALENDAR_EXEC_FANIN = 1 << 7,
    CALENDAR_EXEC_INPUT_OWNER = 1 << 8,
    CALENDAR_EXEC_INPUT_FOLLOWER = 1 << 9,
    CALENDAR_EXEC_PEER = 1 << 10,
    CALENDAR_EXEC_SPMD_WAIT = 1 << 11,
    CALENDAR_EXEC_SPMD_SEND = 1 << 12,
    CALENDAR_EXEC_PACED_WAIT = 1 << 13,
};

struct alignas(16) CalendarExecutionRow {
    uint32_t dispatch_offset;
    uint32_t mix_delta;  // Join delta, helper begin, or a follower's input owner ordinal.
    uint16_t block_index;
    uint16_t block_count;
    uint16_t wait_count;
    uint16_t flags;
};

struct alignas(32) CalendarDispatch {
    uint64_t kernel_entry;
    uint64_t args_address;
    uint64_t done_add_cmd;
    uint32_t waits_offset;
    uint32_t extra_offset;
};

inline constexpr uint32_t CALENDAR_PREFETCH_LINE_BYTES = 64;

struct CalendarArgumentPrefetch {
    uint32_t tensor_distance;  // Backward byte offset from the argument vector to the first descriptor.
    uint16_t argument_bytes;
    uint16_t tensor_bytes;
};

struct CalendarExecutionExtra {
    uint32_t task_id;
    uint32_t local_task_id;
    int32_t shell_task_id;
    uint64_t shell_add_cmd;
    uint64_t predicate_address;
    CalendarArgumentPrefetch prefetch;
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

struct alignas(16) CalendarWait {
    uint64_t read_cmd;
    uint64_t target;
};

struct alignas(128) PercounterCounter {
    uint64_t completion_notify_address;
    uint64_t calendar_defer_head;
    uint32_t completion_notify_target;
    uint32_t calendar_defer_bit;
    uint64_t function_addresses[3];
    uint64_t arguments_address;
    uint64_t predicate_address;
    CalendarArgumentPrefetch prefetch;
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
    uint64_t profile_buffers_offset;
    uint64_t lane_error_claim;
    uint64_t lane_error_task;
    uint64_t lane_error_detail;

    // Allocation precedes the corresponding block's completed publication.
    // Both counters are monotone; equality after all blocks ran permits exit.
    alignas(128) uint64_t async_registered;
    uint64_t async_settled;
    uint64_t aicpu_profile_offset;
    uint64_t task_timing_offset;  // Optional task-timing tail with one private row per lane.
    // The host upload clears these before either processor starts, including on replay.
    alignas(64) uint32_t rejected_exit[108];
};

static_assert(sizeof(PercounterControl) == 896 && offsetof(PercounterControl, calendar_offset) == 160);
static_assert(offsetof(PercounterControl, lane_error) == 120 && offsetof(PercounterControl, counters_offset) == 96);
static_assert(sizeof(CalendarRangeHeader) == 40 && sizeof(CalendarRange) == 64);
static_assert(sizeof(CalendarExecutionRow) == 16 && sizeof(CalendarDispatch) == 32);
static_assert(sizeof(CalendarExecutionExtra) == 40 && sizeof(CalendarWait) == 16 && sizeof(CalendarLocalJoin) == 16);
}  // namespace simpler::percounter
