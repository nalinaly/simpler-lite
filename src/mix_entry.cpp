// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#include <pto/common/kernel_meta.hpp>
#include "members.h"
#include "simt_anchor.h"
#include "lite_lane_loop.h"
#include "records.h"

namespace {
using namespace simpler::percounter;

// 清零通知和簇内 SSBUF 后须有一次全核屏障，复用已有业务核前结束该轮标志交互。
inline __aicore__ void start_wave() {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_ALL);
#if defined(__DAV_VEC__)
    set_intra_block(PIPE_MTE3, 12);
    wait_intra_block(PIPE_S, 13);
#else
    wait_intra_block(PIPE_S, 12);
    wait_intra_block(PIPE_S, 28);
    __builtin_cce_ffts_cross_core_sync(PIPE_FIX, 1U + (11U << 8));
    __builtin_cce_wait_flag_dev(PIPE_S, 11);
    set_intra_block(PIPE_S, 13);
    set_intra_block(PIPE_S, 29);
#endif
    asm volatile("" ::: "memory");
}

inline __aicore__ void execute(__gm__ PercounterControl *control) {
    const uint64_t enter = get_sys_cnt();
    set_atomic_none();
    const unsigned cluster = get_block_idx();
#if defined(__DAV_VEC__)
    const unsigned lane = 1 + __cce_scalar::get_subblockid();
    const unsigned worker = 32 + 2 * cluster + lane - 1;
#else
    const unsigned lane = 0;
    const unsigned worker = cluster;
#endif
    auto *results = reinterpret_cast<__gm__ lite::LaneResult *>(
        reinterpret_cast<__gm__ uint8_t *>(control) + ((control->image_bytes + 127) & ~uint64_t{127}));
    results[worker].count = 0;
    auto *header = scheduler_state_at<CalendarRangeHeader>(control, control->calendar_offset);
    auto *slots = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ uint8_t *>(header) +
                                                      header->notify_slots_offset);
    for (unsigned i = worker; i < header->notify_slots_count; i += lite::workers)
        __builtin_cce_st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t *>(slots[i]), 0);
    if (lane == 1) percounter_clear_mix_signal();
    LaneConfig cfg{};
    cfg.control = control;
    cfg.cluster_count = 32;
    cfg.aiv_per_cluster = 2;
    cfg.cluster_index = cluster;
    cfg.cluster_lane = lane;
    cfg.task_count = control->task_count;
    cfg.counters = scheduler_state_at<PercounterCounter>(control, control->counters_offset);
    cfg.bind_ssbuf(percounter_ssbuf_region(platform_ssbuf_hardware_base_address()));
    cfg.lane_context->global.sub_block_id = lane == 2;
    cfg.lane_context->global.async_present = 0;
    percounter_ssbuf_store_field(&cfg.lane_context->async_touched, uint32_t{0});
    start_wave();
    percounter_calendar_loop(cfg, control->calendar_offset, control->image_bytes);
    results[worker].enter = enter;
    results[worker].begin = cfg.work_window.start_cycle;
    results[worker].end = cfg.work_window.end_cycle;
    results[worker].leave = get_sys_cnt();
    dsb(DSB_ALL);
}
}  // namespace

#if defined(__DAV_VEC__)
#define LITE_ENTRY c2a_full_0_mix_aiv
PTO_SYNCALL_MIX_AIC_KERNEL_META(c2a_full_0_mix_aiv, 1, 2);
#else
#define LITE_ENTRY c2a_full_0_mix_aic
PTO_SYNCALL_MIX_AIC_KERNEL_META(c2a_full_0_mix_aic, 1, 2);
#endif
extern "C" __global__ __aicore__ void LITE_ENTRY(__gm__ simpler::percounter::PercounterControl *state,
                                                 uint64_t simt_metadata_guard) {
#if defined(__DAV_VEC__)
    // CCEC 从入口可见的 SIMD/SIMT 路径生成元数据。正常调用的 guard 固定为零。
    if (simt_metadata_guard) simt_meta_anchor(reinterpret_cast<__gm__ uint32_t *>(state));
#endif
    execute(state);
}
