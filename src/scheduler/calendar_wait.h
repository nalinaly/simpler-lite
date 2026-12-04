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
#include "calendar_abi.h"
#include "abi/intrinsic.h"
#include "records.h"

namespace simpler::percounter {
struct MixSignal {
    volatile uint32_t arrive[3], release[3];
};
inline __aicore__ __ssbuf__ MixSignal *cluster_signal() {
    return reinterpret_cast<__ssbuf__ MixSignal *>(2048);
}
inline __aicore__ void percounter_clear_mix_signal() {
    auto *signal = cluster_signal();
    for (unsigned lane = 0; lane < 3; ++lane) {
        signal->arrive[lane] = 0;
        signal->release[lane] = 0;
    }
    dsb(DSB_ALL);
}
inline __aicore__ void publish(__ssbuf__ volatile uint32_t *token, uint32_t sequence) {
    dsb(DSB_ALL);
    *token = sequence;
}
struct LaneConfig {
    __gm__ PercounterControl *control;
    uint32_t cluster_index, cluster_lane, task_count;
    __ssbuf__ MixSignal *signal;
    PercounterContextPointer lane_context;
    __gm__ lite::LaneResult *result;
    uint64_t start_cycle, end_cycle;
};
inline __aicore__ uint32_t notify_word(uint64_t command) {
    return __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(command & ~CALENDAR_WAIT_TAG_MASK), 0);
}
inline __aicore__ void notify_add(uint64_t command) {
    if (command)
        __builtin_cce_st_dev(uint32_t{1}, reinterpret_cast<__gm__ uint32_t *>(command), 0);
}
inline __aicore__ void delay_retry(uint32_t ticks) {
    if (ticks) {
        const uint64_t start = get_sys_cnt();
        while (get_sys_cnt() - start < ticks) {
        }
    }
}
inline __aicore__ uint32_t retry_cycles(const LaneConfig &cfg, uint32_t blocks, bool helper) {
    return blocks < 16 ? 0 : (helper ? 128U : 256U) + (cfg.cluster_index & 7U) * 12U;
}
inline __aicore__ unsigned retry_scale(uint32_t remaining) {
    return (remaining > 2U) + (remaining > 8U) + (remaining > 16U);
}
// 同步业务核返回后写 ADD。普通与融合等待共用低 24 位计数；高位是导出格式中的延后完成标志。
enum class Poll { Ready, Pending, Invalid };
inline __aicore__ Poll probe(const LaneConfig &cfg, uint64_t command, uint64_t target, uint32_t &remaining) {
    const uint32_t tag = command & CALENDAR_WAIT_TAG_MASK;
    if (!(command & ~CALENDAR_WAIT_TAG_MASK))
        return Poll::Invalid;
    uint32_t bit = 0;
    if (tag == CALENDAR_WAIT_DEFER) {
        const uint32_t index = static_cast<uint8_t>(target >> 24);
        if ((target >> 32) >= cfg.task_count || index < 24 || index >= 32)
            return Poll::Invalid;
        bit = uint32_t{1} << index;
        target &= CALENDAR_COUNT_MASK;
    } else if (tag != CALENDAR_WAIT_NOTIFY || target > CALENDAR_COUNT_MASK) {
        return Poll::Invalid;
    }
    const uint32_t word = notify_word(command);
    const uint32_t count = word & CALENDAR_COUNT_MASK;
    if (count >= target)
        return Poll::Ready;
    remaining = static_cast<uint32_t>(target) - count;
    return (word & bit) ? Poll::Invalid : Poll::Pending;
}
inline __aicore__ bool wait_list(const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t count,
                                 uint32_t retry = 0, bool paced = false) {
    if (paced && count != 1 && count != 2)
        return false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t command = waits[i].read_cmd, target = waits[i].target;
        uint32_t attempts = 0;
        for (;;) {
            uint32_t remaining = 0;
            const auto state = probe(cfg, command, target, remaining);
            if (state == Poll::Ready)
                break;
            if (state == Poll::Invalid)
                return false;
            if (paced)
                delay_retry(300);
            else if (++attempts > 2) {
                const uint32_t scale =
                    (command & CALENDAR_WAIT_TAG_MASK) == CALENDAR_WAIT_DEFER ? retry_scale(remaining) : 1;
                delay_retry(retry * scale);
            }
        }
    }
    return true;
}
// 融合 fan-in 的生产者直接为同一通知字计数；普通 fan-in 的帮助核观察各生产者后代为累加。
inline __aicore__ bool wait_fanin(const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t begin,
                                  uint32_t count, uint32_t retry) {
    const uint64_t command = waits[0].read_cmd, packed = waits[0].target;
    const uint64_t address = command & ~CALENDAR_WAIT_TAG_MASK;
    const uint32_t tag = command & CALENDAR_WAIT_TAG_MASK;
    const uint32_t target = static_cast<uint32_t>(packed), producers = packed >> 32;
    if (!address || !target || target > CALENDAR_COUNT_MASK)
        return false;
    const auto *assigned = waits + 1 + begin;
    if (tag == CALENDAR_WAIT_FUSED_FANIN) {
        if (producers < 2 || producers > CALENDAR_FUSED_FANIN_MAX_PRODUCERS || count > 1 ||
            (count && begin >= producers))
            return false;
        if (count) {
            const auto descriptor = assigned->target;
            if (assigned->read_cmd != (address | CALENDAR_WAIT_DEFER) || (descriptor >> 32) >= cfg.task_count ||
                static_cast<uint32_t>(descriptor) != (((24U + begin) << 24) | target))
                return false;
            uint32_t remaining = 0, attempts = 0;
            for (;;) {
                const auto state = probe(cfg, address | CALENDAR_WAIT_DEFER, descriptor, remaining);
                if (state != Poll::Pending)
                    return state == Poll::Ready;
                if (++attempts > 2 && remaining > 2)
                    delay_retry(retry);
            }
        }
    } else {
        if (tag != CALENDAR_WAIT_NOTIFY || producers || count > CALENDAR_FANIN_TASKS_PER_LANE || begin > target ||
            count > target - begin)
            return false;
        uint32_t pending = (1U << count) - 1, attempts = 0;
        while (pending) {
            for (uint32_t work = pending; work; work &= work - 1) {
                const uint32_t i = __builtin_ctz(work);
                uint32_t remaining = 0;
                const auto state = probe(cfg, assigned[i].read_cmd, assigned[i].target, remaining);
                if (state == Poll::Invalid)
                    return false;
                if (state != Poll::Ready)
                    continue;
                dsb(DSB_ALL);
                notify_add(address + 8);
                pending &= ~(1U << i);
            }
            if (pending && ++attempts > 2)
                delay_retry(retry);
        }
    }
    uint32_t attempts = 0;
    for (;;) {
        const uint32_t value = notify_word(address) & CALENDAR_COUNT_MASK;
        if (value >= target)
            return true;
        if (++attempts > 2)
            delay_retry(retry * retry_scale(target - value));
    }
}
inline __aicore__ bool follow_input(const LaneConfig &cfg, const __gm__ CalendarWait &wait, uint32_t sequence,
                                    bool fanin) {
    if (cfg.cluster_lane == 0)
        return false;
    const uint64_t command = wait.read_cmd, target = wait.target;
    const uint32_t peer = 3 - cfg.cluster_lane;
    const uint32_t interval = fanin ? CALENDAR_FOLLOWER_FANIN_INTERVAL : CALENDAR_FOLLOWER_DONE_INTERVAL;
    uint32_t attempts = 0;
    while (cfg.signal->release[peer] < sequence) {
        if (++attempts % interval)
            continue;
        if (fanin) {
            if ((notify_word(command) & CALENDAR_COUNT_MASK) >= static_cast<uint32_t>(target))
                break;
        } else {
            uint32_t remaining = 0;
            const auto state = probe(cfg, command, target, remaining);
            if (state != Poll::Pending)
                return state == Poll::Ready;
        }
    }
    return true;
}
} // namespace simpler::percounter
