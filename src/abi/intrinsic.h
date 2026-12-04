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

// 逻辑 block 信息由日历调度器写入本簇 SSBUF。MIX 中每个角色有独立的一行。
struct GlobalContext {
    // Meaningful for cooperative AIV kernels: left = 0, right = 1.
    int32_t sub_block_id;
    uint32_t async_present;
    uint64_t async_image_address;
    uint64_t async_image_bytes;
    uint64_t async_run_epoch;
    uint64_t async_group_offset;
    uint32_t async_group_index;
    uint32_t async_output_capture_refused;
};

static_assert(sizeof(GlobalContext) == 48);
static_assert(offsetof(GlobalContext, async_present) == 4 && offsetof(GlobalContext, async_group_index) == 40);
static_assert(offsetof(GlobalContext, async_run_epoch) == 24);

struct LocalContext {
    int32_t block_idx;
    // Logical width, including multi-wave execution, independent of physical core count.
    int32_t block_num;
};

static_assert(sizeof(LocalContext) == 8);

namespace simpler::percounter {

inline constexpr uint32_t PERCOUNTER_CONTEXT_SSBUF_OFFSET = 2816;
inline constexpr uint32_t PERCOUNTER_CONTEXT_SSBUF_STRIDE = 64;

struct PercounterInvocationContext {
    LocalContext local;
    GlobalContext global;
    uint32_t async_touched; // Accessed by the kernel and scheduler on the same lane.
};
static_assert(sizeof(PercounterInvocationContext) == PERCOUNTER_CONTEXT_SSBUF_STRIDE);
static_assert(offsetof(PercounterInvocationContext, global) == 8);

using PercounterContextPointer = volatile __ssbuf__ PercounterInvocationContext *;

inline __aicore__ PercounterContextPointer percounter_current_context() {
#if defined(__DAV_VEC__)
    const uint32_t lane = 1 + static_cast<uint32_t>(__cce_scalar::get_subblockid());
#else
    const uint32_t lane = 0;
#endif
    return reinterpret_cast<PercounterContextPointer>(PERCOUNTER_CONTEXT_SSBUF_OFFSET +
                                                      lane * PERCOUNTER_CONTEXT_SSBUF_STRIDE);
}
}
static __aicore__ inline int32_t get_block_idx(__gm__ int64_t *) {
    return simpler::percounter::percounter_current_context()->local.block_idx;
}

static __aicore__ inline int32_t get_block_num(__gm__ int64_t *) {
    return simpler::percounter::percounter_current_context()->local.block_num;
}

static __aicore__ inline int32_t get_sub_block_id(__gm__ int64_t *) {
    return simpler::percounter::percounter_current_context()->global.sub_block_id;
}
