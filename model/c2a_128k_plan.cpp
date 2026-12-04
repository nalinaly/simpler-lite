// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
// 由 tools/export_plan_cpp.sh 从训练结果生成，所有地址均为逻辑引用。
#include "plan_builder.h"

namespace lite {
using namespace plan;
namespace {
enum Input : uint32_t {
    prev_sublayer,
    prev_residual,
    prev_post_mix,
    prev_residual_mix,
    pre_mix,
    hc_attn_fn,
    hc_attn_scale,
    hc_attn_base,
    attn_norm_weight,
    wq_a,
    wq_a_scale,
    q_norm_weight,
    wq_b,
    wq_b_scale,
    wkv,
    wkv_scale,
    kv_norm_weight,
    attn_sink,
    wo_a,
    wo_a_scale,
    wo_b,
    wo_b_scale,
    rope_cos,
    rope_sin,
    window_slots,
    window_indices,
    window_cache,
    compressed_cache,
    token_to_req_indices,
    compressed_lens,
    index_cache,
    index_block_table,
    position_ids,
    compressed_rope_cos,
    compressed_rope_sin,
    compressor_wkv,
    compressor_wgate,
    query_start_loc,
    state_block_table,
    state_cache,
    compressor_norm_weight,
    compressed_slots,
    index_wk,
    index_norm_weight,
    index_wq_b,
    index_wq_b_scale,
    index_weights_proj,
    topk_indices,
    hc_ffn_fn,
    hc_ffn_scale,
    hc_ffn_base,
    ffn_norm_weight,
    attention_hidden,
    ffn_input,
    x_mixed,
    next_pre_mix,
    post_mix,
    residual_mix,
};

// 每行依次为任务、block、逻辑角色、同步标志、等待数、会合偏移或协作分工。
constexpr Row kAic0Range0[] = {
    {15, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {19, 10, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12816},  // qb_early_aic
    {21, 6, AIC, 0, 3, 13456},  // _batched_index_score_aic
    {23, 16, AIC, CALENDAR_EXEC_FANIN, 1, 0},  // qb_plain
    {32, 14, AIC, CALENDAR_EXEC_SYNC_START, 3, 13952},  // _flash_attention_wvo_aic
    {33, 14, AIC, CALENDAR_EXEC_SYNC_START, 2, 14464},  // _native_wv_o_hc_aic
};
constexpr Row kAic1Range1[] = {
    {15, 5, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {18, 7, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13088},  // _index_key_owner_cube
    {21, 2, AIC, 0, 3, 13440},  // _batched_index_score_aic
    {23, 26, AIC, CALENDAR_EXEC_FANIN, 1, 1},  // qb_plain
    {32, 18, AIC, CALENDAR_EXEC_SYNC_START, 3, 14016},  // _flash_attention_wvo_aic
    {33, 23, AIC, CALENDAR_EXEC_SYNC_START, 2, 14608},  // _native_wv_o_hc_aic
};
constexpr Row kAic2Range2[] = {
    {15, 6, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {19, 23, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12768},  // qb_early_aic
    {21, 5, AIC, 0, 3, 13216},  // _batched_index_score_aic
    {23, 28, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 1, AIC, CALENDAR_EXEC_SYNC_START, 3, 13744},  // _flash_attention_wvo_aic
    {33, 3, AIC, CALENDAR_EXEC_SYNC_START, 2, 14288},  // _native_wv_o_hc_aic
};
constexpr Row kAic3Range3[] = {
    {15, 4, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {19, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12752},  // qb_early_aic
    {21, 9, AIC, 0, 3, 13232},  // _batched_index_score_aic
    {23, 21, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 3, AIC, CALENDAR_EXEC_SYNC_START, 3, 13776},  // _flash_attention_wvo_aic
    {33, 19, AIC, CALENDAR_EXEC_SYNC_START, 2, 14544},  // _native_wv_o_hc_aic
};
constexpr Row kAic4Range4[] = {
    {15, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {19, 6, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12736},  // qb_early_aic
    {21, 4, AIC, 0, 3, 13248},  // _batched_index_score_aic
    {23, 23, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 6, AIC, CALENDAR_EXEC_SYNC_START, 3, 13824},  // _flash_attention_wvo_aic
    {33, 18, AIC, CALENDAR_EXEC_SYNC_START, 2, 14528},  // _native_wv_o_hc_aic
};
constexpr Row kAic5Range5[] = {
    {15, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {14, 12, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12720},  // idx_q_fused_reg_aic
    {19, 8, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13008},  // qb_early_aic
    {21, 16, AIC, 0, 3, 13664},  // _batched_index_score_aic
    {23, 0, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 31, AIC, CALENDAR_EXEC_SYNC_START, 3, 14224},  // _flash_attention_wvo_aic
    {33, 26, AIC, CALENDAR_EXEC_SYNC_START, 2, 14656},  // _native_wv_o_hc_aic
};
constexpr Row kAic6Range6[] = {
    {15, 7, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {14, 7, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12704},  // idx_q_fused_reg_aic
    {19, 3, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13040},  // qb_early_aic
    {21, 28, AIC, 0, 3, 13680},  // _batched_index_score_aic
    {23, 3, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 28, AIC, CALENDAR_EXEC_SYNC_START, 3, 14176},  // _flash_attention_wvo_aic
    {33, 12, AIC, CALENDAR_EXEC_SYNC_START, 2, 14432},  // _native_wv_o_hc_aic
};
constexpr Row kAic7Range7[] = {
    {15, 3, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {14, 15, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12656},  // idx_q_fused_reg_aic
    {19, 16, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12928},  // qb_early_aic
    {21, 19, AIC, 0, 3, 13584},  // _batched_index_score_aic
    {23, 6, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 26, AIC, CALENDAR_EXEC_SYNC_START, 3, 14144},  // _flash_attention_wvo_aic
    {33, 29, AIC, CALENDAR_EXEC_SYNC_START, 2, 14704},  // _native_wv_o_hc_aic
};
constexpr Row kAic8Range8[] = {
    {15, 8, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // c2a_current_hidden_pair
    {14, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12528},  // idx_q_fused_reg_aic
    {18, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13120},  // _index_key_owner_cube
    {21, 11, AIC, 0, 3, 13408},  // _batched_index_score_aic
    {23, 11, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 17, AIC, CALENDAR_EXEC_SYNC_START, 3, 14000},  // _flash_attention_wvo_aic
    {33, 27, AIC, CALENDAR_EXEC_SYNC_START, 2, 14672},  // _native_wv_o_hc_aic
};
constexpr Row kAic9Range9[] = {
    {10, 13, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 5, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12544},  // idx_q_fused_reg_aic
    {18, 6, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13104},  // _index_key_owner_cube
    {21, 31, AIC, 0, 3, 13424},  // _batched_index_score_aic
    {23, 31, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 16, AIC, CALENDAR_EXEC_SYNC_START, 3, 13984},  // _flash_attention_wvo_aic
    {33, 30, AIC, CALENDAR_EXEC_SYNC_START, 2, 14720},  // _native_wv_o_hc_aic
};
constexpr Row kAic10Range10[] = {
    {10, 7, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 10, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12560},  // idx_q_fused_reg_aic
    {19, 7, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13056},  // qb_early_aic
    {21, 18, AIC, 0, 3, 13696},  // _batched_index_score_aic
    {23, 4, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 23, AIC, CALENDAR_EXEC_SYNC_START, 3, 14096},  // _flash_attention_wvo_aic
    {33, 28, AIC, CALENDAR_EXEC_SYNC_START, 2, 14688},  // _native_wv_o_hc_aic
};
constexpr Row kAic11Range11[] = {
    {10, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 11, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12576},  // idx_q_fused_reg_aic
    {19, 18, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13024},  // qb_early_aic
    {21, 25, AIC, 0, 3, 13648},  // _batched_index_score_aic
    {23, 5, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 24, AIC, CALENDAR_EXEC_SYNC_START, 3, 14112},  // _flash_attention_wvo_aic
    {33, 21, AIC, CALENDAR_EXEC_SYNC_START, 2, 14576},  // _native_wv_o_hc_aic
};
constexpr Row kAic12Range12[] = {
    {10, 3, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 8, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12592},  // idx_q_fused_reg_aic
    {19, 19, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12992},  // qb_early_aic
    {21, 24, AIC, 0, 3, 13632},  // _batched_index_score_aic
    {23, 30, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 27, AIC, CALENDAR_EXEC_SYNC_START, 3, 14160},  // _flash_attention_wvo_aic
    {33, 31, AIC, CALENDAR_EXEC_SYNC_START, 2, 14736},  // _native_wv_o_hc_aic
};
constexpr Row kAic13Range13[] = {
    {10, 11, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 14, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12608},  // idx_q_fused_reg_aic
    {19, 22, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12912},  // qb_early_aic
    {21, 23, AIC, 0, 3, 13536},  // _batched_index_score_aic
    {23, 25, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 20, AIC, CALENDAR_EXEC_SYNC_START, 3, 14048},  // _flash_attention_wvo_aic
    {33, 13, AIC, CALENDAR_EXEC_SYNC_START, 2, 14448},  // _native_wv_o_hc_aic
};
constexpr Row kAic14Range14[] = {
    {10, 4, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 3, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12512},  // idx_q_fused_reg_aic
    {18, 4, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13136},  // _index_key_owner_cube
    {21, 12, AIC, 0, 3, 13376},  // _batched_index_score_aic
    {23, 17, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 13, AIC, CALENDAR_EXEC_SYNC_START, 3, 13936},  // _flash_attention_wvo_aic
    {33, 17, AIC, CALENDAR_EXEC_SYNC_START, 2, 14512},  // _native_wv_o_hc_aic
};
constexpr Row kAic15Range15[] = {
    {10, 14, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 4, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12496},  // idx_q_fused_reg_aic
    {18, 5, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13152},  // _index_key_owner_cube
    {21, 7, AIC, 0, 3, 13360},  // _batched_index_score_aic
    {23, 9, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 12, AIC, CALENDAR_EXEC_SYNC_START, 3, 13920},  // _flash_attention_wvo_aic
    {33, 7, AIC, CALENDAR_EXEC_SYNC_START, 2, 14352},  // _native_wv_o_hc_aic
};
constexpr Row kAic16Range16[] = {
    {10, 12, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 6, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12480},  // idx_q_fused_reg_aic
    {18, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13168},  // _index_key_owner_cube
    {21, 1, AIC, 0, 3, 13344},  // _batched_index_score_aic
    {23, 29, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 8, AIC, CALENDAR_EXEC_SYNC_START, 3, 13856},  // _flash_attention_wvo_aic
    {33, 2, AIC, CALENDAR_EXEC_SYNC_START, 2, 14272},  // _native_wv_o_hc_aic
};
constexpr Row kAic17Range17[] = {
    {10, 10, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12464},  // idx_q_fused_reg_aic
    {18, 3, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13184},  // _index_key_owner_cube
    {21, 14, AIC, 0, 3, 13328},  // _batched_index_score_aic
    {23, 2, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 9, AIC, CALENDAR_EXEC_SYNC_START, 3, 13872},  // _flash_attention_wvo_aic
    {33, 8, AIC, CALENDAR_EXEC_SYNC_START, 2, 14368},  // _native_wv_o_hc_aic
};
constexpr Row kAic18Range18[] = {
    {10, 18, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {14, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12448},  // idx_q_fused_reg_aic
    {18, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13200},  // _index_key_owner_cube
    {21, 8, AIC, 0, 3, 13312},  // _batched_index_score_aic
    {23, 14, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 11, AIC, CALENDAR_EXEC_SYNC_START, 3, 13904},  // _flash_attention_wvo_aic
    {33, 1, AIC, CALENDAR_EXEC_SYNC_START, 2, 14256},  // _native_wv_o_hc_aic
};
constexpr Row kAic19Range19[] = {
    {10, 9, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 7, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 13, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12832},  // qb_early_aic
    {21, 30, AIC, 0, 3, 13472},  // _batched_index_score_aic
    {23, 22, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 0, AIC, CALENDAR_EXEC_SYNC_START, 3, 13728},  // _flash_attention_wvo_aic
    {33, 0, AIC, CALENDAR_EXEC_SYNC_START, 2, 14240},  // _native_wv_o_hc_aic
};
constexpr Row kAic20Range20[] = {
    {10, 6, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 6, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 9, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12848},  // qb_early_aic
    {21, 15, AIC, 0, 3, 13488},  // _batched_index_score_aic
    {23, 19, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 4, AIC, CALENDAR_EXEC_SYNC_START, 3, 13792},  // _flash_attention_wvo_aic
    {33, 5, AIC, CALENDAR_EXEC_SYNC_START, 2, 14320},  // _native_wv_o_hc_aic
};
constexpr Row kAic21Range21[] = {
    {10, 15, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 4, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 21, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12864},  // qb_early_aic
    {21, 29, AIC, 0, 3, 13504},  // _batched_index_score_aic
    {23, 15, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 5, AIC, CALENDAR_EXEC_SYNC_START, 3, 13808},  // _flash_attention_wvo_aic
    {33, 11, AIC, CALENDAR_EXEC_SYNC_START, 2, 14416},  // _native_wv_o_hc_aic
};
constexpr Row kAic22Range22[] = {
    {10, 19, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 5, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 12, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12880},  // qb_early_aic
    {21, 27, AIC, 0, 3, 13520},  // _batched_index_score_aic
    {23, 1, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 30, AIC, CALENDAR_EXEC_SYNC_START, 3, 14208},  // _flash_attention_wvo_aic
    {33, 6, AIC, CALENDAR_EXEC_SYNC_START, 2, 14336},  // _native_wv_o_hc_aic
};
constexpr Row kAic23Range23[] = {
    {10, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 17, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12896},  // qb_early_aic
    {21, 21, AIC, 0, 3, 13552},  // _batched_index_score_aic
    {23, 7, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 21, AIC, CALENDAR_EXEC_SYNC_START, 3, 14064},  // _flash_attention_wvo_aic
    {33, 22, AIC, CALENDAR_EXEC_SYNC_START, 2, 14592},  // _native_wv_o_hc_aic
};
constexpr Row kAic24Range24[] = {
    {10, 17, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 14, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12800},  // qb_early_aic
    {21, 0, AIC, 0, 3, 13392},  // _batched_index_score_aic
    {23, 24, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 15, AIC, CALENDAR_EXEC_SYNC_START, 3, 13968},  // _flash_attention_wvo_aic
    {33, 10, AIC, CALENDAR_EXEC_SYNC_START, 2, 14400},  // _native_wv_o_hc_aic
};
constexpr Row kAic25Range25[] = {
    {10, 16, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 15, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12944},  // qb_early_aic
    {21, 17, AIC, 0, 3, 13600},  // _batched_index_score_aic
    {23, 27, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 29, AIC, CALENDAR_EXEC_SYNC_START, 3, 14192},  // _flash_attention_wvo_aic
    {33, 24, AIC, CALENDAR_EXEC_SYNC_START, 2, 14624},  // _native_wv_o_hc_aic
};
constexpr Row kAic26Range26[] = {
    {10, 5, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {30, 3, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // hc_linear
    {19, 20, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 13072},  // qb_early_aic
    {21, 22, AIC, 0, 3, 13712},  // _batched_index_score_aic
    {23, 20, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 19, AIC, CALENDAR_EXEC_SYNC_START, 3, 14032},  // _flash_attention_wvo_aic
    {33, 20, AIC, CALENDAR_EXEC_SYNC_START, 2, 14560},  // _native_wv_o_hc_aic
};
constexpr Row kAic27Range27[] = {
    {10, 8, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {24, 6, AIC, 0, 0, 0},  // proj_kv
    {19, 11, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12784},  // qb_early_aic
    {21, 13, AIC, 0, 3, 13280},  // _batched_index_score_aic
    {23, 12, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 7, AIC, CALENDAR_EXEC_SYNC_START, 3, 13840},  // _flash_attention_wvo_aic
    {33, 16, AIC, CALENDAR_EXEC_SYNC_START, 2, 14496},  // _native_wv_o_hc_aic
};
constexpr Row kAic28Range28[] = {
    {10, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_q_a
    {24, 4, AIC, 0, 0, 0},  // proj_kv
    {19, 4, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12688},  // qb_early_aic
    {21, 3, AIC, 0, 3, 13296},  // _batched_index_score_aic
    {23, 13, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 10, AIC, CALENDAR_EXEC_SYNC_START, 3, 13888},  // _flash_attention_wvo_aic
    {33, 9, AIC, CALENDAR_EXEC_SYNC_START, 2, 14384},  // _native_wv_o_hc_aic
};
constexpr Row kAic29Range29[] = {
    {24, 0, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_kv
    {24, 3, AIC, 0, 0, 0},  // proj_kv
    {14, 9, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12624},  // idx_q_fused_reg_aic
    {19, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12976},  // qb_early_aic
    {21, 26, AIC, 0, 3, 13616},  // _batched_index_score_aic
    {23, 8, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 25, AIC, CALENDAR_EXEC_SYNC_START, 3, 14128},  // _flash_attention_wvo_aic
    {33, 15, AIC, CALENDAR_EXEC_SYNC_START, 2, 14480},  // _native_wv_o_hc_aic
};
constexpr Row kAic30Range30[] = {
    {24, 1, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_kv
    {24, 5, AIC, 0, 0, 0},  // proj_kv
    {14, 13, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12640},  // idx_q_fused_reg_aic
    {19, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12960},  // qb_early_aic
    {21, 20, AIC, 0, 3, 13568},  // _batched_index_score_aic
    {23, 10, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 22, AIC, CALENDAR_EXEC_SYNC_START, 3, 14080},  // _flash_attention_wvo_aic
    {33, 25, AIC, CALENDAR_EXEC_SYNC_START, 2, 14640},  // _native_wv_o_hc_aic
};
constexpr Row kAic31Range31[] = {
    {24, 2, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 0},  // proj_kv
    {24, 7, AIC, 0, 0, 0},  // proj_kv
    {19, 5, AIC, CALENDAR_EXEC_PACED_WAIT, 1, 12672},  // qb_early_aic
    {21, 10, AIC, 0, 3, 13264},  // _batched_index_score_aic
    {23, 18, AIC, CALENDAR_EXEC_FANIN, 0, 0},  // qb_plain
    {32, 2, AIC, CALENDAR_EXEC_SYNC_START, 3, 13760},  // _flash_attention_wvo_aic
    {33, 4, AIC, CALENDAR_EXEC_SYNC_START, 2, 14304},  // _native_wv_o_hc_aic
};
constexpr Row kAiv0Range32[] = {
    {8, 39, AIV0, 0, 0, 0},  // hc_attention_input
    {25, 9, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // norm_rope_publish
    {19, 10, AIV0, 0, 0, 12816},  // qb_early_aiv
    {21, 6, AIV0, 0, 0, 13456},  // _batched_index_score_aiv
    {22, 36, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 14, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13952},  // _flash_attention_wvo_aiv
    {33, 14, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14464},  // _native_wv_o_hc_aiv
    {34, 2, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv1Range33[] = {
    {8, 26, AIV0, 0, 0, 0},  // hc_attention_input
    {25, 5, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // norm_rope_publish
    {31, 4, AIV0, CALENDAR_EXEC_FANIN, 1, 0},  // mhc_sinkhorn
    {21, 6, AIV1, 0, 0, 13456},  // _batched_index_score_aiv
    {22, 51, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 5},  // _deepseek_select
    {32, 14, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13952},  // _flash_attention_wvo_aiv
    {33, 14, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14464},  // _native_wv_o_hc_aiv
    {34, 4, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 8},  // _ffn_owned_pair
};
constexpr Row kAiv2Range34[] = {
    {8, 43, AIV0, 0, 0, 0},  // hc_attention_input
    {25, 1, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // norm_rope_publish
    {18, 7, AIV0, 0, 0, 13088},  // _index_key_owner_vector
    {21, 2, AIV0, 0, 0, 13440},  // _batched_index_score_aiv
    {22, 6, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 18, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14016},  // _flash_attention_wvo_aiv
    {33, 23, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14608},  // _native_wv_o_hc_aiv
    {34, 13, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv3Range35[] = {
    {8, 27, AIV0, 0, 0, 0},  // hc_attention_input
    {25, 3, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // norm_rope_publish
    {18, 7, AIV1, 0, 0, 13088},  // _index_key_owner_vector
    {21, 2, AIV1, 0, 0, 13440},  // _batched_index_score_aiv
    {22, 19, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 5},  // _deepseek_select
    {32, 18, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14016},  // _flash_attention_wvo_aiv
    {33, 23, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14608},  // _native_wv_o_hc_aiv
    {34, 47, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 8},  // _ffn_owned_pair
};
constexpr Row kAiv4Range36[] = {
    {8, 41, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 5, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // q_norm_quant
    {19, 23, AIV0, 0, 0, 12768},  // qb_early_aiv
    {21, 5, AIV0, 0, 0, 13216},  // _batched_index_score_aiv
    {22, 35, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 1, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13744},  // _flash_attention_wvo_aiv
    {33, 3, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14288},  // _native_wv_o_hc_aiv
    {34, 43, AIV0, 0, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv5Range37[] = {
    {8, 38, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 1, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // q_norm_quant
    {16, 5, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // _compress_rows
    {31, 11, AIV0, CALENDAR_EXEC_FANIN, 1, 1},  // mhc_sinkhorn
    {21, 5, AIV1, 0, 0, 13216},  // _batched_index_score_aiv
    {22, 60, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 5},  // _deepseek_select
    {32, 1, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13744},  // _flash_attention_wvo_aiv
    {33, 3, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14288},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv6Range38[] = {
    {8, 24, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 2, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // q_norm_quant
    {19, 0, AIV0, 0, 0, 12752},  // qb_early_aiv
    {21, 9, AIV0, 0, 0, 13232},  // _batched_index_score_aiv
    {22, 54, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 3, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13776},  // _flash_attention_wvo_aiv
    {33, 19, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14544},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv7Range39[] = {
    {8, 42, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 8, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // q_norm_quant
    {16, 7, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // _compress_rows
    {31, 8, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 9, AIV1, 0, 0, 13232},  // _batched_index_score_aiv
    {22, 44, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 5},  // _deepseek_select
    {32, 3, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13776},  // _flash_attention_wvo_aiv
    {33, 19, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14544},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv8Range40[] = {
    {8, 45, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 6, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // q_norm_quant
    {19, 6, AIV0, 0, 0, 12736},  // qb_early_aiv
    {21, 4, AIV0, 0, 0, 13248},  // _batched_index_score_aiv
    {22, 43, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 6, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13824},  // _flash_attention_wvo_aiv
    {33, 18, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14528},  // _native_wv_o_hc_aiv
    {34, 26, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv9Range41[] = {
    {8, 40, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 10, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // q_norm_quant
    {16, 13, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // _compress_rows
    {31, 10, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 4, AIV1, 0, 0, 13248},  // _batched_index_score_aiv
    {22, 37, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 5},  // _deepseek_select
    {32, 6, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13824},  // _flash_attention_wvo_aiv
    {33, 18, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14528},  // _native_wv_o_hc_aiv
    {34, 1, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 8},  // _ffn_owned_pair
};
constexpr Row kAiv10Range42[] = {
    {8, 22, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 0, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // q_norm_quant
    {14, 12, AIV0, 0, 0, 12720},  // idx_q_fused_reg_aiv
    {19, 8, AIV0, 0, 0, 13008},  // qb_early_aiv
    {21, 16, AIV0, 0, 0, 13664},  // _batched_index_score_aiv
    {22, 15, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 31, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14224},  // _flash_attention_wvo_aiv
    {33, 26, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14656},  // _native_wv_o_hc_aiv
    {34, 25, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv11Range43[] = {
    {8, 35, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 4, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // q_norm_quant
    {14, 12, AIV1, 0, 0, 12720},  // idx_q_fused_reg_aiv
    {21, 16, AIV1, 0, 0, 13664},  // _batched_index_score_aiv
    {22, 26, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 31, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14224},  // _flash_attention_wvo_aiv
    {33, 26, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14656},  // _native_wv_o_hc_aiv
    {34, 8, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv12Range44[] = {
    {8, 34, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 9, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // q_norm_quant
    {14, 7, AIV0, 0, 0, 12704},  // idx_q_fused_reg_aiv
    {19, 3, AIV0, 0, 0, 13040},  // qb_early_aiv
    {21, 28, AIV0, 0, 0, 13680},  // _batched_index_score_aiv
    {22, 3, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 28, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14176},  // _flash_attention_wvo_aiv
    {33, 12, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14432},  // _native_wv_o_hc_aiv
    {34, 17, AIV0, 0, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv13Range45[] = {
    {8, 21, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 3, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // q_norm_quant
    {14, 7, AIV1, 0, 0, 12704},  // idx_q_fused_reg_aiv
    {21, 28, AIV1, 0, 0, 13680},  // _batched_index_score_aiv
    {22, 22, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 28, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14176},  // _flash_attention_wvo_aiv
    {33, 12, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14432},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv14Range46[] = {
    {8, 31, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 7, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // q_norm_quant
    {14, 15, AIV0, 0, 0, 12656},  // idx_q_fused_reg_aiv
    {19, 16, AIV0, 0, 0, 12928},  // qb_early_aiv
    {21, 19, AIV0, 0, 0, 13584},  // _batched_index_score_aiv
    {22, 29, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 26, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14144},  // _flash_attention_wvo_aiv
    {33, 29, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14704},  // _native_wv_o_hc_aiv
    {34, 12, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv15Range47[] = {
    {8, 46, AIV0, 0, 0, 0},  // hc_attention_input
    {13, 11, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // q_norm_quant
    {14, 15, AIV1, 0, 0, 12656},  // idx_q_fused_reg_aiv
    {21, 19, AIV1, 0, 0, 13584},  // _batched_index_score_aiv
    {22, 20, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 26, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14144},  // _flash_attention_wvo_aiv
    {33, 29, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14704},  // _native_wv_o_hc_aiv
    {34, 16, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv16Range48[] = {
    {8, 47, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 5, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // hc_rms
    {14, 2, AIV0, 0, 0, 12528},  // idx_q_fused_reg_aiv
    {18, 1, AIV0, 0, 0, 13120},  // _index_key_owner_vector
    {21, 11, AIV0, 0, 0, 13408},  // _batched_index_score_aiv
    {22, 7, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 17, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14000},  // _flash_attention_wvo_aiv
    {33, 27, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14672},  // _native_wv_o_hc_aiv
    {34, 7, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv17Range49[] = {
    {8, 25, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 9, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // hc_rms
    {14, 2, AIV1, 0, 0, 12528},  // idx_q_fused_reg_aiv
    {18, 1, AIV1, 0, 0, 13120},  // _index_key_owner_vector
    {21, 11, AIV1, 0, 0, 13408},  // _batched_index_score_aiv
    {22, 31, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 17, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14000},  // _flash_attention_wvo_aiv
    {33, 27, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14672},  // _native_wv_o_hc_aiv
    {34, 20, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv18Range50[] = {
    {8, 17, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 8, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // hc_rms
    {14, 5, AIV0, 0, 0, 12544},  // idx_q_fused_reg_aiv
    {18, 6, AIV0, 0, 0, 13104},  // _index_key_owner_vector
    {21, 31, AIV0, 0, 0, 13424},  // _batched_index_score_aiv
    {22, 8, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 16, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13984},  // _flash_attention_wvo_aiv
    {33, 30, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14720},  // _native_wv_o_hc_aiv
    {34, 15, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv19Range51[] = {
    {8, 36, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 1, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // hc_rms
    {14, 5, AIV1, 0, 0, 12544},  // idx_q_fused_reg_aiv
    {18, 6, AIV1, 0, 0, 13104},  // _index_key_owner_vector
    {21, 31, AIV1, 0, 0, 13424},  // _batched_index_score_aiv
    {22, 42, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 16, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13984},  // _flash_attention_wvo_aiv
    {33, 30, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14720},  // _native_wv_o_hc_aiv
    {34, 24, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv20Range52[] = {
    {8, 19, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 4, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // hc_rms
    {14, 10, AIV0, 0, 0, 12560},  // idx_q_fused_reg_aiv
    {19, 7, AIV0, 0, 0, 13056},  // qb_early_aiv
    {21, 18, AIV0, 0, 0, 13696},  // _batched_index_score_aiv
    {22, 18, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 23, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14096},  // _flash_attention_wvo_aiv
    {33, 28, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14688},  // _native_wv_o_hc_aiv
    {34, 29, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv21Range53[] = {
    {8, 11, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 11, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // hc_rms
    {14, 10, AIV1, 0, 0, 12560},  // idx_q_fused_reg_aiv
    {21, 18, AIV1, 0, 0, 13696},  // _batched_index_score_aiv
    {22, 30, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 23, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14096},  // _flash_attention_wvo_aiv
    {33, 28, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14688},  // _native_wv_o_hc_aiv
    {34, 18, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv22Range54[] = {
    {8, 16, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 10, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // hc_rms
    {14, 11, AIV0, 0, 0, 12576},  // idx_q_fused_reg_aiv
    {19, 18, AIV0, 0, 0, 13024},  // qb_early_aiv
    {21, 25, AIV0, 0, 0, 13648},  // _batched_index_score_aiv
    {22, 23, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 24, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14112},  // _flash_attention_wvo_aiv
    {33, 21, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14576},  // _native_wv_o_hc_aiv
    {34, 42, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv23Range55[] = {
    {8, 12, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 0, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // hc_rms
    {14, 11, AIV1, 0, 0, 12576},  // idx_q_fused_reg_aiv
    {21, 25, AIV1, 0, 0, 13648},  // _batched_index_score_aiv
    {22, 28, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 24, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14112},  // _flash_attention_wvo_aiv
    {33, 21, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14576},  // _native_wv_o_hc_aiv
    {34, 28, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv24Range56[] = {
    {8, 37, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 7, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // hc_rms
    {14, 8, AIV0, 0, 0, 12592},  // idx_q_fused_reg_aiv
    {19, 19, AIV0, 0, 0, 12992},  // qb_early_aiv
    {21, 24, AIV0, 0, 0, 13632},  // _batched_index_score_aiv
    {22, 24, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 27, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14160},  // _flash_attention_wvo_aiv
    {33, 31, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14736},  // _native_wv_o_hc_aiv
    {34, 21, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv25Range57[] = {
    {8, 20, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 2, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // hc_rms
    {14, 8, AIV1, 0, 0, 12592},  // idx_q_fused_reg_aiv
    {21, 24, AIV1, 0, 0, 13632},  // _batched_index_score_aiv
    {22, 21, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 27, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14160},  // _flash_attention_wvo_aiv
    {33, 31, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14736},  // _native_wv_o_hc_aiv
    {34, 30, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv26Range58[] = {
    {8, 14, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 3, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // hc_rms
    {14, 14, AIV0, 0, 0, 12608},  // idx_q_fused_reg_aiv
    {19, 22, AIV0, 0, 0, 12912},  // qb_early_aiv
    {21, 23, AIV0, 0, 0, 13536},  // _batched_index_score_aiv
    {22, 9, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 20, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14048},  // _flash_attention_wvo_aiv
    {33, 13, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14448},  // _native_wv_o_hc_aiv
    {34, 11, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv27Range59[] = {
    {8, 7, AIV0, 0, 0, 0},  // hc_attention_input
    {28, 6, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // hc_rms
    {14, 14, AIV1, 0, 0, 12608},  // idx_q_fused_reg_aiv
    {21, 23, AIV1, 0, 0, 13536},  // _batched_index_score_aiv
    {22, 25, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 20, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14048},  // _flash_attention_wvo_aiv
    {33, 13, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14448},  // _native_wv_o_hc_aiv
    {34, 37, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv28Range60[] = {
    {8, 6, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 15, AIV0, 0, 0, 0},  // hc_post
    {14, 3, AIV0, 0, 0, 12512},  // idx_q_fused_reg_aiv
    {18, 4, AIV0, 0, 0, 13136},  // _index_key_owner_vector
    {21, 12, AIV0, 0, 0, 13376},  // _batched_index_score_aiv
    {22, 50, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 13, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13936},  // _flash_attention_wvo_aiv
    {33, 17, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14512},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv29Range61[] = {
    {8, 15, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 16, AIV0, 0, 0, 0},  // hc_post
    {14, 3, AIV1, 0, 0, 12512},  // idx_q_fused_reg_aiv
    {18, 4, AIV1, 0, 0, 13136},  // _index_key_owner_vector
    {21, 12, AIV1, 0, 0, 13376},  // _batched_index_score_aiv
    {22, 38, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 13, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13936},  // _flash_attention_wvo_aiv
    {33, 17, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14512},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv30Range62[] = {
    {8, 10, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 45, AIV0, 0, 0, 0},  // hc_post
    {14, 4, AIV0, 0, 0, 12496},  // idx_q_fused_reg_aiv
    {18, 5, AIV0, 0, 0, 13152},  // _index_key_owner_vector
    {21, 7, AIV0, 0, 0, 13360},  // _batched_index_score_aiv
    {22, 34, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 12, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13920},  // _flash_attention_wvo_aiv
    {33, 7, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14352},  // _native_wv_o_hc_aiv
    {34, 0, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv31Range63[] = {
    {8, 30, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 24, AIV0, 0, 0, 0},  // hc_post
    {14, 4, AIV1, 0, 0, 12496},  // idx_q_fused_reg_aiv
    {18, 5, AIV1, 0, 0, 13152},  // _index_key_owner_vector
    {21, 7, AIV1, 0, 0, 13360},  // _batched_index_score_aiv
    {22, 46, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 12, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13920},  // _flash_attention_wvo_aiv
    {33, 7, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14352},  // _native_wv_o_hc_aiv
    {34, 45, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv32Range64[] = {
    {8, 29, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 21, AIV0, 0, 0, 0},  // hc_post
    {14, 6, AIV0, 0, 0, 12480},  // idx_q_fused_reg_aiv
    {18, 0, AIV0, 0, 0, 13168},  // _index_key_owner_vector
    {21, 1, AIV0, 0, 0, 13344},  // _batched_index_score_aiv
    {22, 40, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 8, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13856},  // _flash_attention_wvo_aiv
    {33, 2, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14272},  // _native_wv_o_hc_aiv
    {34, 22, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv33Range65[] = {
    {8, 4, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 49, AIV0, 0, 0, 0},  // hc_post
    {14, 6, AIV1, 0, 0, 12480},  // idx_q_fused_reg_aiv
    {18, 0, AIV1, 0, 0, 13168},  // _index_key_owner_vector
    {21, 1, AIV1, 0, 0, 13344},  // _batched_index_score_aiv
    {22, 56, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 8, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13856},  // _flash_attention_wvo_aiv
    {33, 2, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14272},  // _native_wv_o_hc_aiv
    {34, 19, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv34Range66[] = {
    {8, 23, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 23, AIV0, 0, 0, 0},  // hc_post
    {14, 1, AIV0, 0, 0, 12464},  // idx_q_fused_reg_aiv
    {18, 3, AIV0, 0, 0, 13184},  // _index_key_owner_vector
    {21, 14, AIV0, 0, 0, 13328},  // _batched_index_score_aiv
    {22, 59, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 9, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13872},  // _flash_attention_wvo_aiv
    {33, 8, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14368},  // _native_wv_o_hc_aiv
    {34, 31, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv35Range67[] = {
    {8, 0, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 18, AIV0, 0, 0, 0},  // hc_post
    {14, 1, AIV1, 0, 0, 12464},  // idx_q_fused_reg_aiv
    {18, 3, AIV1, 0, 0, 13184},  // _index_key_owner_vector
    {21, 14, AIV1, 0, 0, 13328},  // _batched_index_score_aiv
    {22, 49, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 9, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13872},  // _flash_attention_wvo_aiv
    {33, 8, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14368},  // _native_wv_o_hc_aiv
    {34, 5, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv36Range68[] = {
    {8, 1, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 35, AIV0, 0, 0, 0},  // hc_post
    {14, 0, AIV0, 0, 0, 12448},  // idx_q_fused_reg_aiv
    {18, 2, AIV0, 0, 0, 13200},  // _index_key_owner_vector
    {21, 8, AIV0, 0, 0, 13312},  // _batched_index_score_aiv
    {22, 45, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 11, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13904},  // _flash_attention_wvo_aiv
    {33, 1, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14256},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv37Range69[] = {
    {8, 13, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 34, AIV0, 0, 0, 0},  // hc_post
    {14, 0, AIV1, 0, 0, 12448},  // idx_q_fused_reg_aiv
    {18, 2, AIV1, 0, 0, 13200},  // _index_key_owner_vector
    {21, 8, AIV1, 0, 0, 13312},  // _batched_index_score_aiv
    {22, 48, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 11, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13904},  // _flash_attention_wvo_aiv
    {33, 1, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14256},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv38Range70[] = {
    {8, 2, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 27, AIV0, 0, 0, 0},  // hc_post
    {16, 9, AIV0, CALENDAR_EXEC_FANIN, 1, 0},  // _compress_rows
    {19, 13, AIV0, 0, 0, 12832},  // qb_early_aiv
    {21, 30, AIV0, 0, 0, 13472},  // _batched_index_score_aiv
    {22, 39, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 0, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13728},  // _flash_attention_wvo_aiv
    {33, 0, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14240},  // _native_wv_o_hc_aiv
    {34, 35, AIV0, 0, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv39Range71[] = {
    {8, 33, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 19, AIV0, 0, 0, 0},  // hc_post
    {16, 1, AIV0, CALENDAR_EXEC_FANIN, 1, 1},  // _compress_rows
    {31, 0, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 30, AIV1, 0, 0, 13472},  // _batched_index_score_aiv
    {22, 33, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 0, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13728},  // _flash_attention_wvo_aiv
    {33, 0, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14240},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv40Range72[] = {
    {8, 44, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 31, AIV0, 0, 0, 0},  // hc_post
    {16, 4, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER, 0, 0},  // _compress_rows
    {19, 9, AIV0, 0, 0, 12848},  // qb_early_aiv
    {21, 15, AIV0, 0, 0, 13488},  // _batched_index_score_aiv
    {22, 52, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 4, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13792},  // _flash_attention_wvo_aiv
    {33, 5, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14320},  // _native_wv_o_hc_aiv
    {34, 40, AIV0, 0, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv41Range73[] = {
    {8, 3, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 38, AIV0, 0, 0, 0},  // hc_post
    {16, 15, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_FOLLOWER, 0, 3},  // _compress_rows
    {31, 5, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 15, AIV1, 0, 0, 13488},  // _batched_index_score_aiv
    {22, 55, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 4, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13792},  // _flash_attention_wvo_aiv
    {33, 5, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14320},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv42Range74[] = {
    {8, 5, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 39, AIV0, 0, 0, 0},  // hc_post
    {16, 12, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER, 0, 0},  // _compress_rows
    {19, 21, AIV0, 0, 0, 12864},  // qb_early_aiv
    {21, 29, AIV0, 0, 0, 13504},  // _batched_index_score_aiv
    {22, 58, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 5, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13808},  // _flash_attention_wvo_aiv
    {33, 11, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14416},  // _native_wv_o_hc_aiv
    {34, 3, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv43Range75[] = {
    {8, 32, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 26, AIV0, 0, 0, 0},  // hc_post
    {16, 2, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_FOLLOWER, 0, 3},  // _compress_rows
    {31, 7, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 29, AIV1, 0, 0, 13504},  // _batched_index_score_aiv
    {22, 32, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 5, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13808},  // _flash_attention_wvo_aiv
    {33, 11, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14416},  // _native_wv_o_hc_aiv
    {34, 9, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv44Range76[] = {
    {8, 28, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 25, AIV0, 0, 0, 0},  // hc_post
    {16, 8, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER, 0, 0},  // _compress_rows
    {19, 12, AIV0, 0, 0, 12880},  // qb_early_aiv
    {21, 27, AIV0, 0, 0, 13520},  // _batched_index_score_aiv
    {22, 5, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 30, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14208},  // _flash_attention_wvo_aiv
    {33, 6, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14336},  // _native_wv_o_hc_aiv
    {34, 32, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv45Range77[] = {
    {8, 9, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 44, AIV0, 0, 0, 0},  // hc_post
    {16, 14, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_FOLLOWER, 0, 3},  // _compress_rows
    {31, 6, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 27, AIV1, 0, 0, 13520},  // _batched_index_score_aiv
    {22, 11, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 30, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14208},  // _flash_attention_wvo_aiv
    {33, 6, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14336},  // _native_wv_o_hc_aiv
    {34, 44, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
constexpr Row kAiv46Range78[] = {
    {8, 18, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 22, AIV0, 0, 0, 0},  // hc_post
    {16, 6, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // _compress_rows
    {19, 17, AIV0, 0, 0, 12896},  // qb_early_aiv
    {21, 21, AIV0, 0, 0, 13552},  // _batched_index_score_aiv
    {22, 27, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 21, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14064},  // _flash_attention_wvo_aiv
    {33, 22, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14592},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv47Range79[] = {
    {8, 8, AIV0, 0, 0, 0},  // hc_attention_input
    {26, 54, AIV0, 0, 0, 0},  // hc_post
    {25, 7, AIV0, 0, 1, 0},  // norm_rope_publish
    {31, 9, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 21, AIV1, 0, 0, 13552},  // _batched_index_score_aiv
    {22, 12, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 21, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14064},  // _flash_attention_wvo_aiv
    {33, 22, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14592},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv48Range80[] = {
    {5, 0, AIV0, 0, 0, 0},  // _compress_plan
    {25, 11, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // norm_rope_publish
    {19, 14, AIV0, 0, 0, 12800},  // qb_early_aiv
    {21, 0, AIV0, 0, 0, 13392},  // _batched_index_score_aiv
    {22, 63, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 15, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13968},  // _flash_attention_wvo_aiv
    {33, 10, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14400},  // _native_wv_o_hc_aiv
    {34, 23, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv49Range81[] = {
    {3, 0, AIV0, 0, 0, 0},  // _score_prepare
    {26, 51, AIV0, 0, 0, 0},  // hc_post
    {26, 56, AIV0, 0, 0, 0},  // hc_post
    {25, 8, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 2},  // norm_rope_publish
    {16, 11, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // _compress_rows
    {21, 0, AIV1, 0, 0, 13392},  // _batched_index_score_aiv
    {22, 0, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 5},  // _deepseek_select
    {32, 15, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13968},  // _flash_attention_wvo_aiv
    {33, 10, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14400},  // _native_wv_o_hc_aiv
    {34, 38, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 8},  // _ffn_owned_pair
};
constexpr Row kAiv50Range82[] = {
    {26, 6, AIV0, 0, 0, 0},  // hc_post
    {26, 40, AIV0, 0, 0, 0},  // hc_post
    {26, 30, AIV0, 0, 0, 0},  // hc_post
    {16, 0, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER, 0, 0},  // _compress_rows
    {19, 15, AIV0, 0, 0, 12944},  // qb_early_aiv
    {21, 17, AIV0, 0, 0, 13600},  // _batched_index_score_aiv
    {22, 4, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 29, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14192},  // _flash_attention_wvo_aiv
    {33, 24, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14624},  // _native_wv_o_hc_aiv
    {34, 6, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv51Range83[] = {
    {26, 4, AIV0, 0, 0, 0},  // hc_post
    {26, 48, AIV0, 0, 0, 0},  // hc_post
    {26, 62, AIV0, 0, 0, 0},  // hc_post
    {16, 3, AIV0, CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_FOLLOWER, 0, 4},  // _compress_rows
    {21, 17, AIV1, 0, 0, 13600},  // _batched_index_score_aiv
    {22, 14, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 7},  // _deepseek_select
    {32, 29, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14192},  // _flash_attention_wvo_aiv
    {33, 24, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14624},  // _native_wv_o_hc_aiv
    {34, 27, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 10},  // _ffn_owned_pair
};
constexpr Row kAiv52Range84[] = {
    {26, 7, AIV0, 0, 0, 0},  // hc_post
    {26, 59, AIV0, 0, 0, 0},  // hc_post
    {26, 46, AIV0, 0, 0, 0},  // hc_post
    {25, 6, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // norm_rope_publish
    {19, 20, AIV0, 0, 0, 13072},  // qb_early_aiv
    {21, 22, AIV0, 0, 0, 13712},  // _batched_index_score_aiv
    {22, 10, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 19, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14032},  // _flash_attention_wvo_aiv
    {33, 20, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14560},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv53Range85[] = {
    {26, 12, AIV0, 0, 0, 0},  // hc_post
    {26, 42, AIV0, 0, 0, 0},  // hc_post
    {26, 43, AIV0, 0, 0, 0},  // hc_post
    {25, 2, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 4},  // norm_rope_publish
    {31, 3, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 22, AIV1, 0, 0, 13712},  // _batched_index_score_aiv
    {22, 17, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 7},  // _deepseek_select
    {32, 19, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14032},  // _flash_attention_wvo_aiv
    {33, 20, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14560},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv54Range86[] = {
    {26, 9, AIV0, 0, 0, 0},  // hc_post
    {26, 41, AIV0, 0, 0, 0},  // hc_post
    {26, 50, AIV0, 0, 0, 0},  // hc_post
    {25, 4, AIV0, 0, 1, 0},  // norm_rope_publish
    {19, 11, AIV0, 0, 0, 12784},  // qb_early_aiv
    {21, 13, AIV0, 0, 0, 13280},  // _batched_index_score_aiv
    {22, 62, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 7, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13840},  // _flash_attention_wvo_aiv
    {33, 16, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14496},  // _native_wv_o_hc_aiv
    {34, 33, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv55Range87[] = {
    {26, 5, AIV0, 0, 0, 0},  // hc_post
    {26, 47, AIV0, 0, 0, 0},  // hc_post
    {26, 52, AIV0, 0, 0, 0},  // hc_post
    {16, 10, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // _compress_rows
    {21, 13, AIV1, 0, 0, 13280},  // _batched_index_score_aiv
    {22, 57, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 7},  // _deepseek_select
    {32, 7, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13840},  // _flash_attention_wvo_aiv
    {33, 16, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14496},  // _native_wv_o_hc_aiv
    {34, 46, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 10},  // _ffn_owned_pair
};
constexpr Row kAiv56Range88[] = {
    {26, 10, AIV0, 0, 0, 0},  // hc_post
    {26, 58, AIV0, 0, 0, 0},  // hc_post
    {26, 28, AIV0, 0, 0, 0},  // hc_post
    {19, 4, AIV0, 0, 0, 12688},  // qb_early_aiv
    {21, 3, AIV0, 0, 0, 13296},  // _batched_index_score_aiv
    {22, 47, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 10, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13888},  // _flash_attention_wvo_aiv
    {33, 9, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14384},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv57Range89[] = {
    {26, 14, AIV0, 0, 0, 0},  // hc_post
    {26, 32, AIV0, 0, 0, 0},  // hc_post
    {26, 36, AIV0, 0, 0, 0},  // hc_post
    {25, 10, AIV0, 0, 1, 0},  // norm_rope_publish
    {31, 1, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 3, AIV1, 0, 0, 13296},  // _batched_index_score_aiv
    {22, 53, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 10, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13888},  // _flash_attention_wvo_aiv
    {33, 9, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14384},  // _native_wv_o_hc_aiv
};
constexpr Row kAiv58Range90[] = {
    {26, 3, AIV0, 0, 0, 0},  // hc_post
    {26, 33, AIV0, 0, 0, 0},  // hc_post
    {26, 17, AIV0, 0, 0, 0},  // hc_post
    {14, 9, AIV0, 0, 0, 12624},  // idx_q_fused_reg_aiv
    {19, 1, AIV0, 0, 0, 12976},  // qb_early_aiv
    {21, 26, AIV0, 0, 0, 13616},  // _batched_index_score_aiv
    {22, 16, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 25, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14128},  // _flash_attention_wvo_aiv
    {33, 15, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14480},  // _native_wv_o_hc_aiv
    {34, 34, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv59Range91[] = {
    {26, 57, AIV0, 0, 0, 0},  // hc_post
    {26, 0, AIV0, 0, 0, 0},  // hc_post
    {26, 61, AIV0, 0, 0, 0},  // hc_post
    {14, 9, AIV1, 0, 0, 12624},  // idx_q_fused_reg_aiv
    {21, 26, AIV1, 0, 0, 13616},  // _batched_index_score_aiv
    {22, 13, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 7},  // _deepseek_select
    {32, 25, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14128},  // _flash_attention_wvo_aiv
    {33, 15, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14480},  // _native_wv_o_hc_aiv
    {34, 39, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 10},  // _ffn_owned_pair
};
constexpr Row kAiv60Range92[] = {
    {26, 55, AIV0, 0, 0, 0},  // hc_post
    {26, 53, AIV0, 0, 0, 0},  // hc_post
    {26, 20, AIV0, 0, 0, 0},  // hc_post
    {14, 13, AIV0, 0, 0, 12640},  // idx_q_fused_reg_aiv
    {19, 2, AIV0, 0, 0, 12960},  // qb_early_aiv
    {21, 20, AIV0, 0, 0, 13568},  // _batched_index_score_aiv
    {22, 1, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 22, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14080},  // _flash_attention_wvo_aiv
    {33, 25, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14640},  // _native_wv_o_hc_aiv
    {34, 36, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv61Range93[] = {
    {26, 13, AIV0, 0, 0, 0},  // hc_post
    {26, 1, AIV0, 0, 0, 0},  // hc_post
    {26, 63, AIV0, 0, 0, 0},  // hc_post
    {14, 13, AIV1, 0, 0, 12640},  // idx_q_fused_reg_aiv
    {21, 20, AIV1, 0, 0, 13568},  // _batched_index_score_aiv
    {22, 2, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 7},  // _deepseek_select
    {32, 22, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14080},  // _flash_attention_wvo_aiv
    {33, 25, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14640},  // _native_wv_o_hc_aiv
    {34, 41, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 10},  // _ffn_owned_pair
};
constexpr Row kAiv62Range94[] = {
    {26, 2, AIV0, 0, 0, 0},  // hc_post
    {26, 60, AIV0, 0, 0, 0},  // hc_post
    {26, 37, AIV0, 0, 0, 0},  // hc_post
    {19, 5, AIV0, 0, 0, 12672},  // qb_early_aiv
    {21, 10, AIV0, 0, 0, 13264},  // _batched_index_score_aiv
    {22, 61, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _deepseek_select
    {32, 2, AIV0, CALENDAR_EXEC_SYNC_START, 0, 13760},  // _flash_attention_wvo_aiv
    {33, 4, AIV0, CALENDAR_EXEC_SYNC_START, 0, 14304},  // _native_wv_o_hc_aiv
    {34, 14, AIV0, CALENDAR_EXEC_INPUT_OWNER, 1, 0},  // _ffn_owned_pair
};
constexpr Row kAiv63Range95[] = {
    {26, 11, AIV0, 0, 0, 0},  // hc_post
    {26, 8, AIV0, 0, 0, 0},  // hc_post
    {26, 29, AIV0, 0, 0, 0},  // hc_post
    {25, 0, AIV0, 0, 1, 0},  // norm_rope_publish
    {31, 2, AIV0, CALENDAR_EXEC_FANIN, 0, 0},  // mhc_sinkhorn
    {21, 10, AIV1, 0, 0, 13264},  // _batched_index_score_aiv
    {22, 41, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 6},  // _deepseek_select
    {32, 2, AIV1, CALENDAR_EXEC_SYNC_START, 0, 13760},  // _flash_attention_wvo_aiv
    {33, 4, AIV1, CALENDAR_EXEC_SYNC_START, 0, 14304},  // _native_wv_o_hc_aiv
    {34, 10, AIV0, CALENDAR_EXEC_INPUT_FOLLOWER, 0, 9},  // _ffn_owned_pair
};
}  // namespace

ModelPlan make_c2a_128k_plan() {
    PercounterControl control{};
    control.task_count = 35;
    control.sink_count = 1;
    control.sinks_offset = 896;
    control.mix_task_count = 6;
    control.max_sync_blocks[2] = 32;
    control.table_task_count = 35;
    control.requires_mix_init = 1;
    control.counters_offset = 1280;
    control.cluster_count = 32;
    control.aiv_per_cluster = 2;
    control.graph_storage_count = 35;
    control.calendar_offset = 1929216;
    control.image_bytes = 1953160;
    control.async_groups_offset = 7808;
    control.async_entries_offset = 21632;
    control.sdma_guards_offset = 5760;
    control.async_run_epoch = 1;
    control.async_completions_offset = 242816;
    control.async_completion_capacity = 775;
    control.scheduler_timeout_cycles = 20000000000;
    CalendarRangeHeader calendar{};
    calendar.worker_count = 96;
    calendar.worker_index_offset = 17320;
    calendar.range_offset = 17728;
    calendar.range_count = 96;
    calendar.notify_slots_offset = 23872;
    calendar.notify_slots_count = 9;
    Builder b(2060928, 36543488, 1953280, 120, 775, control, calendar);
    b.model.inputs = {
        {"prev_sublayer", 983040, 0, 1},
        {"prev_residual", 7864320, 0, 1},
        {"prev_post_mix", 1536, 0, 1},
        {"prev_residual_mix", 6144, 0, 1},
        {"pre_mix", 1536, 0, 1},
        {"hc_attn_fn", 1966080, 0, 0},
        {"hc_attn_scale", 12, 0, 0},
        {"hc_attn_base", 96, 0, 0},
        {"attn_norm_weight", 10240, 0, 0},
        {"wq_a", 6553600, 0, 0},
        {"wq_a_scale", 204800, 0, 0},
        {"q_norm_weight", 2560, 0, 0},
        {"wq_b", 41943040, 0, 0},
        {"wq_b_scale", 1310720, 0, 0},
        {"wkv", 2621440, 0, 0},
        {"wkv_scale", 81920, 0, 0},
        {"kv_norm_weight", 1024, 0, 0},
        {"attn_sink", 256, 0, 0},
        {"wo_a", 33554432, 0, 0},
        {"wo_a_scale", 1048576, 0, 0},
        {"wo_b", 41943040, 0, 0},
        {"wo_b_scale", 1310720, 0, 0},
        {"rope_cos", 12288, 0, 1},
        {"rope_sin", 12288, 0, 1},
        {"window_slots", 768, 0, 1},
        {"window_indices", 49152, 0, 1},
        {"window_cache", 2230272, 1, 0},
        {"compressed_cache", 302303232, 1, 0},
        {"token_to_req_indices", 384, 0, 1},
        {"compressed_lens", 384, 0, 1},
        {"index_cache", 71377152, 1, 0},
        {"index_block_table", 65600, 0, 0},
        {"position_ids", 384, 0, 1},
        {"compressed_rope_cos", 12288, 0, 1},
        {"compressed_rope_sin", 12288, 0, 1},
        {"compressor_wkv", 5242880, 0, 0},
        {"compressor_wgate", 5242880, 0, 0},
        {"query_start_loc", 68, 0, 1},
        {"state_block_table", 64, 0, 0},
        {"state_cache", 557056, 1, 0},
        {"compressor_norm_weight", 1024, 0, 0},
        {"compressed_slots", 768, 0, 1},
        {"index_wk", 131072, 0, 0},
        {"index_norm_weight", 256, 0, 0},
        {"index_wq_b", 5242880, 0, 0},
        {"index_wq_b_scale", 163840, 0, 0},
        {"index_weights_proj", 327680, 0, 0},
        {"topk_indices", 196608, 1, 0},
        {"hc_ffn_fn", 1966080, 0, 0},
        {"hc_ffn_scale", 12, 0, 0},
        {"hc_ffn_base", 96, 0, 0},
        {"ffn_norm_weight", 10240, 0, 0},
        {"attention_hidden", 7864320, 1, 0},
        {"ffn_input", 983040, 1, 0},
        {"x_mixed", 983040, 1, 0},
        {"next_pre_mix", 1536, 1, 0},
        {"post_mix", 1536, 1, 0},
        {"residual_mix", 6144, 1, 0},
    };
    b.put(896, uint32_t{34});  // 汇点任务

    // t3 _score_prepare：完成计数、核入口、张量视图和实参。
    b.counter(3, 0, 1, 16777216, {0, 1, 0}, 2033536, {384, 64, 384});
    b.view(2033152, input(token_to_req_indices), DataType::INT32, 384, 0, {96}, {1});
    b.view(2033280, input(compressed_lens), DataType::INT32, 384, 0, {96}, {1});
    b.view(2033408, workspace(2061312), DataType::INT32, 1024, 0, {33, 2}, {2, 1});
    b.arguments(2033536, {2033152, 2033280, 2033408}, {0, 96});

    // t5 _compress_plan：完成计数、核入口、张量视图和实参。
    b.counter(5, 6, 10, 33554432, {0, 2, 0}, 2034688, {768, 64, 768});
    b.view(2033920, input(token_to_req_indices), DataType::INT32, 384, 0, {96}, {1});
    b.view(2034048, input(position_ids), DataType::INT32, 384, 0, {96}, {1});
    b.view(2034176, input(compressed_slots), DataType::INT64, 768, 0, {96}, {1});
    b.view(2034304, input(query_start_loc), DataType::INT32, 68, 0, {17}, {1});
    b.view(2034432, input(state_block_table), DataType::INT32, 64, 0, {16, 1}, {1, 1});
    b.view(2034560, workspace(2062336), DataType::INT64, 50176, 0, {1552, 4}, {4, 1});
    b.arguments(2034688, {2033920, 2034048, 2034176, 2034304, 2034432, 2034560}, {96, 17});

    // t8 hc_attention_input：完成计数、核入口、张量视图和实参。
    b.counter(8, 1, 48, 16777216, {0, 3, 0}, 2036224, {1152, 128, 1152});
    b.view(2035072, input(attn_norm_weight), DataType::BFLOAT16, 10240, 0, {5120}, {1});
    b.view(2035200, input(prev_sublayer), DataType::BFLOAT16, 983040, 0, {96, 5120}, {5120, 1});
    b.view(2035328, input(prev_residual), DataType::FLOAT32, 7864320, 0, {96, 20480}, {20480, 1});
    b.view(2035456, input(prev_post_mix), DataType::FLOAT32, 1536, 0, {96, 4}, {4, 1});
    b.view(2035584, input(pre_mix), DataType::FLOAT32, 1536, 0, {96, 4}, {4, 1});
    b.view(2035712, input(prev_residual_mix), DataType::FLOAT32, 6144, 0, {96, 16}, {16, 1});
    b.view(2035840, workspace(2112512), DataType::BFLOAT16, 983040, 0, {96, 5120}, {5120, 1});
    b.view(2035968, workspace(3095552), DataType::FP8E4M3FN, 491520, 0, {96, 5120}, {5120, 1});
    b.view(2036096, workspace(3587072), DataType::FP8E8M0, 15360, 0, {480, 32}, {32, 1});
    b.arguments(2036224, {2035072, 2035200, 2035328, 2035456, 2035584, 2035712, 2035840, 2035968, 2036096}, {96, 96});

    // t10 proj_q_a：完成计数、核入口、张量视图和实参。
    b.counter(10, 1, 68, 33554432, {4, 0, 0}, 2037248, {640, 64, 640});
    b.view(2036608, workspace(3587072), DataType::FP8E8M0, 15360, 0, {1, 15360}, {15360, 1});
    b.view(2036736, workspace(3602432), DataType::BFLOAT16, 245760, 0, {96, 1280}, {1280, 1});
    b.view(2036864, workspace(3095552), DataType::FP8E4M3FN, 491520, 0, {96, 5120}, {5120, 1});
    b.view(2036992, input(wq_a), DataType::FP8E4M3FN, 6553600, 0, {5120, 1280}, {1280, 1});
    b.view(2037120, input(wq_a_scale), DataType::FP8E8M0, 204800, 0, {160, 1280}, {1280, 1});
    b.arguments(2037248, {2036608, 2036736, 2036864, 2036992, 2037120}, {20, 96});

    // t13 q_norm_quant：完成计数、核入口、张量视图和实参。
    b.counter(13, 1, 80, 67108864, {0, 5, 0}, 2038272, {640, 64, 640});
    b.view(2037632, workspace(3602432), DataType::BFLOAT16, 245760, 0, {96, 1280}, {1280, 1});
    b.view(2037760, input(q_norm_weight), DataType::BFLOAT16, 2560, 0, {1280}, {1});
    b.view(2037888, workspace(3848192), DataType::BFLOAT16, 245760, 0, {96, 1280}, {1280, 1});
    b.view(2038016, workspace(4093952), DataType::FP8E4M3FN, 122880, 0, {96, 1280}, {1280, 1});
    b.view(2038144, workspace(4216832), DataType::FP8E8M0, 4096, 0, {120, 32}, {32, 1});
    b.arguments(2038272, {2037632, 2037760, 2037888, 2038016, 2038144}, {8, 96, 96});

    // t14 idx_q_fused_reg_aic：完成计数、核入口、张量视图和实参。
    b.counter(14, 1, 128, 134217728, {6, 7, 7}, 2039680, {1024, 128, 1024});
    b.view(2038656, workspace(4220928), DataType::UINT8, 196608, 0, {96, 2048}, {2048, 1});
    b.view(2038784, workspace(4417536), DataType::FP8E8M0, 12288, 0, {96, 128}, {128, 1});
    b.view(2038912, input(index_wq_b), DataType::FP8E4M3FN, 5242880, 0, {1280, 4096}, {4096, 1});
    b.view(2039040, input(index_wq_b_scale), DataType::FP8E8M0, 163840, 0, {40, 4096}, {4096, 1});
    b.view(2039168, workspace(4093952), DataType::FP8E4M3FN, 122880, 0, {96, 1280}, {1280, 1});
    b.view(2039296, workspace(4216832), DataType::FP8E8M0, 4096, 0, {3840}, {1});
    b.view(2039424, input(rope_cos), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2039552, input(rope_sin), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.arguments(2039680, {2038656, 2038784, 2038912, 2039040, 2039168, 2039296, 2039424, 2039552}, {96});

    // t15 c2a_current_hidden_pair：完成计数、核入口、张量视图和实参。
    b.counter(15, 6, 10, 16777216, {12, 0, 0}, 2040960, {896, 128, 896});
    b.view(2040064, workspace(4429824), DataType::FLOAT32, 196608, 0, {96, 512}, {512, 1});
    b.view(2040192, workspace(4626432), DataType::FLOAT32, 196608, 0, {96, 512}, {512, 1});
    b.view(2040320, workspace(4823040), DataType::BFLOAT16, 6144, 0, {96, 32}, {32, 1});
    b.view(2040448, workspace(2112512), DataType::BFLOAT16, 983040, 0, {96, 5120}, {5120, 1});
    b.view(2040576, input(compressor_wkv), DataType::BFLOAT16, 5242880, 0, {1, 32, 320, 16, 16}, {2621440, 81920, 256, 16, 1});
    b.view(2040704, input(compressor_wgate), DataType::BFLOAT16, 5242880, 0, {1, 32, 320, 16, 16}, {2621440, 81920, 256, 16, 1});
    b.view(2040832, input(index_weights_proj), DataType::BFLOAT16, 327680, 0, {1, 2, 320, 16, 16}, {163840, 81920, 256, 16, 1});
    b.arguments(2040960, {2040064, 2040192, 2040320, 2040448, 2040576, 2040704, 2040832}, {9, 9, 96});

    // t16 _compress_rows：完成计数、核入口、张量视图和实参。
    b.counter(16, 2, 16, 16777216, {0, 13, 0}, 2042496, {1152, 128, 1152});
    b.view(2041344, workspace(4626432), DataType::FLOAT32, 196608, 0, {96, 512}, {512, 1});
    b.view(2041472, workspace(4429824), DataType::FLOAT32, 196608, 0, {96, 512}, {512, 1});
    b.view(2041600, input(state_cache), DataType::FLOAT32, 557056, 0, {136, 1024}, {1024, 1});
    b.view(2041728, input(compressor_norm_weight), DataType::BFLOAT16, 1024, 0, {512}, {1});
    b.view(2041856, workspace(4829184), DataType::BFLOAT16, 98304, 0, {96, 512}, {512, 1});
    b.view(2041984, input(compressed_rope_cos), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2042112, input(compressed_rope_sin), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2042240, input(compressed_cache), DataType::UINT8, 302303232, 0, {1049664, 288}, {288, 1});
    b.view(2042368, workspace(2062336), DataType::INT64, 50176, 0, {1552, 4}, {4, 1});
    b.arguments(2042496, {2041344, 2041472, 2041600, 2041728, 2041856, 2041984, 2042112, 2042240, 2042368}, {});

    // t18 _index_key_owner_cube：完成计数、核入口、张量视图和实参。
    b.counter(18, 2, 40, 33554432, {14, 15, 15}, 2043904, {1024, 128, 1024});
    b.view(2042880, workspace(4829184), DataType::BFLOAT16, 98304, 0, {96, 512}, {512, 1});
    b.view(2043008, input(index_wk), DataType::BFLOAT16, 131072, 0, {1, 8, 32, 16, 16}, {65536, 8192, 256, 16, 1});
    b.view(2043136, input(index_norm_weight), DataType::BFLOAT16, 256, 0, {128}, {1});
    b.view(2043264, input(compressed_rope_cos), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2043392, input(compressed_rope_sin), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2043520, input(compressed_slots), DataType::INT64, 768, 0, {1, 96}, {96, 1});
    b.view(2043648, input(index_cache), DataType::UINT8, 71377152, 0, {16401, 4352}, {4352, 1});
    b.view(2043776, workspace(4927488), DataType::BFLOAT16, 196608, 0, {768, 128}, {128, 1});
    b.arguments(2043904, {2042880, 2043008, 2043136, 2043264, 2043392, 2043520, 2043648, 2043776}, {96});

    // t19 qb_early_aic：完成计数、核入口、张量视图和实参。
    b.counter(19, 3, 48, 16777216, {16, 17, 0}, 2045184, {896, 128, 896});
    b.view(2044288, workspace(5124096), DataType::BFLOAT16, 6291456, 0, {96, 32768}, {32768, 1});
    b.view(2044416, workspace(4093952), DataType::FP8E4M3FN, 122880, 0, {96, 1280}, {1280, 1});
    b.view(2044544, workspace(4216832), DataType::FP8E8M0, 4096, 0, {96, 40}, {40, 1});
    b.view(2044672, input(rope_cos), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2044800, input(rope_sin), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2044928, input(wq_b_scale), DataType::FP8E8M0, 1310720, 0, {40, 32768}, {32768, 1});
    b.view(2045056, input(wq_b), DataType::FP8E4M3FN, 41943040, 0, {1280, 32768}, {32768, 1});
    b.arguments(2045184, {2044288, 2044416, 2044544, 2044672, 2044800, 2044928, 2045056}, {1, 24, 24, 96, 96, 4});

    // t21 _batched_index_score_aic：完成计数、核入口、张量视图和实参。
    b.counter(21, 2, 136, 67108864, {18, 19, 19}, 2046848, {1280, 128, 1280});
    b.view(2045568, workspace(4220928), DataType::UINT8, 196608, 0, {96, 2048}, {2048, 1});
    b.view(2045696, workspace(4417536), DataType::FP8E8M0, 12288, 0, {96, 128}, {128, 1});
    b.view(2045824, workspace(4823040), DataType::BFLOAT16, 6144, 0, {96, 32}, {32, 1});
    b.view(2045952, input(index_cache), DataType::UINT8, 71377152, 0, {16401, 64, 1, 68}, {4352, 68, 68, 1});
    b.view(2046080, input(index_cache), DataType::UINT8, 71377152, 0, {16401, 64, 1, 68}, {4352, 68, 68, 1});
    b.view(2046208, input(index_block_table), DataType::INT32, 65600, 0, {16, 1025}, {1025, 1});
    b.view(2046336, input(token_to_req_indices), DataType::INT32, 384, 0, {96}, {1});
    b.view(2046464, input(compressed_lens), DataType::INT32, 384, 0, {96}, {1});
    b.view(2046592, workspace(2061312), DataType::INT32, 1024, 0, {33, 2}, {2, 1});
    b.view(2046720, workspace(11415552), DataType::BFLOAT16, 12632064, 0, {96, 65792}, {65792, 1});
    b.arguments(2046848, {2045568, 2045696, 2045824, 2045952, 2046080, 2046208, 2046336, 2046464, 2046592, 2046720}, {96});

    // t22 _deepseek_select：完成计数、核入口、张量视图和实参。
    b.counter(22, 2, 200, 134217728, {0, 20, 0}, 2047872, {640, 128, 640});
    b.view(2047232, workspace(11415552), DataType::BFLOAT16, 12632064, 0, {96, 65792}, {65792, 1});
    b.view(2047360, input(compressed_lens), DataType::INT32, 384, 0, {96}, {1});
    b.view(2047488, input(topk_indices), DataType::INT32, 196608, 0, {96, 512}, {512, 1});
    b.view(2047616, input(index_block_table), DataType::INT32, 65600, 0, {16, 1025}, {1025, 1});
    b.view(2047744, input(token_to_req_indices), DataType::INT32, 384, 0, {96}, {1});
    b.arguments(2047872, {2047232, 2047360, 2047488, 2047616, 2047744}, {1, 96, 0, 64});

    // t23 qb_plain：完成计数、核入口、张量视图和实参。
    b.counter(23, 3, 80, 33554432, {21, 0, 0}, 2048896, {640, 64, 640});
    b.view(2048256, workspace(5124096), DataType::BFLOAT16, 6291456, 0, {96, 32768}, {32768, 1});
    b.view(2048384, input(wq_b_scale), DataType::FP8E8M0, 1310720, 0, {40, 32768}, {32768, 1});
    b.view(2048512, workspace(4093952), DataType::FP8E4M3FN, 122880, 0, {96, 1280}, {1280, 1});
    b.view(2048640, input(wq_b), DataType::FP8E4M3FN, 41943040, 0, {1280, 32768}, {32768, 1});
    b.view(2048768, workspace(4216832), DataType::FP8E8M0, 4096, 0, {1, 3840}, {3840, 1});
    b.arguments(2048896, {2048256, 2048384, 2048512, 2048640, 2048768}, {32});

    // t24 proj_kv：完成计数、核入口、张量视图和实参。
    b.counter(24, 4, 8, 16777216, {22, 0, 0}, 2049920, {640, 64, 640});
    b.view(2049280, workspace(24047616), DataType::BFLOAT16, 98304, 0, {96, 512}, {512, 1});
    b.view(2049408, workspace(3587072), DataType::FP8E8M0, 15360, 0, {15360}, {1});
    b.view(2049536, input(wkv_scale), DataType::FP8E8M0, 81920, 0, {160, 512}, {512, 1});
    b.view(2049664, workspace(3095552), DataType::FP8E4M3FN, 491520, 0, {96, 5120}, {5120, 1});
    b.view(2049792, input(wkv), DataType::FP8E4M3FN, 2621440, 0, {5120, 512}, {512, 1});
    b.arguments(2049920, {2049280, 2049408, 2049536, 2049664, 2049792}, {8, 96});

    // t25 norm_rope_publish：完成计数、核入口、张量视图和实参。
    b.counter(25, 4, 20, 33554432, {0, 23, 0}, 2051072, {768, 64, 768});
    b.view(2050304, workspace(24047616), DataType::BFLOAT16, 98304, 0, {96, 512}, {512, 1});
    b.view(2050432, input(kv_norm_weight), DataType::BFLOAT16, 1024, 0, {512}, {1});
    b.view(2050560, input(rope_cos), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2050688, input(rope_sin), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2050816, input(window_slots), DataType::INT64, 768, 0, {96}, {1});
    b.view(2050944, input(window_cache), DataType::UINT8, 2230272, 0, {4224, 528}, {528, 1});
    b.arguments(2051072, {2050304, 2050432, 2050560, 2050688, 2050816, 2050944}, {96});

    // t26 hc_post：完成计数、核入口、张量视图和实参。
    b.counter(26, 5, 64, 16777216, {0, 24, 0}, 2052096, {640, 64, 640});
    b.view(2051456, input(prev_sublayer), DataType::BFLOAT16, 983040, 0, {96, 5120}, {5120, 1});
    b.view(2051584, input(prev_post_mix), DataType::FLOAT32, 1536, 0, {96, 4}, {4, 1});
    b.view(2051712, input(prev_residual_mix), DataType::FLOAT32, 6144, 0, {96, 16}, {16, 1});
    b.view(2051840, input(prev_residual), DataType::FLOAT32, 7864320, 0, {384, 5120}, {5120, 1});
    b.view(2051968, workspace(24145920), DataType::FLOAT32, 7864320, 0, {384, 5120}, {5120, 1});
    b.arguments(2052096, {2051456, 2051584, 2051712, 2051840, 2051968}, {192});

    // t28 hc_rms：完成计数、核入口、张量视图和实参。
    b.counter(28, 7, 20, 33554432, {0, 25, 0}, 2052736, {256, 64, 256});
    b.view(2052480, workspace(32010240), DataType::FLOAT32, 1024, 0, {96, 1}, {1, 1});
    b.view(2052608, workspace(24145920), DataType::FLOAT32, 7864320, 0, {96, 20480}, {20480, 1});
    b.arguments(2052736, {2052480, 2052608}, {96, 12, 12});

    // t30 hc_linear：完成计数、核入口、张量视图和实参。
    b.counter(30, 7, 20, 16777216, {26, 0, 0}, 2053504, {384, 64, 384});
    b.view(2053120, workspace(24145920), DataType::FLOAT32, 7864320, 0, {96, 20480}, {20480, 1});
    b.view(2053248, input(hc_attn_fn), DataType::FLOAT32, 1966080, 0, {24, 20480}, {20480, 1});
    b.view(2053376, workspace(32011264), DataType::FLOAT32, 49152, 0, {384, 32}, {32, 1});
    b.arguments(2053504, {2053120, 2053248, 2053376}, {96, 96, 8});

    // t31 mhc_sinkhorn：完成计数、核入口、张量视图和实参。
    b.counter(31, 5, 76, 33554432, {0, 27, 0}, 2054784, {896, 128, 896});
    b.view(2053888, workspace(32011264), DataType::FLOAT32, 49152, 0, {384, 32}, {32, 1});
    b.view(2054016, workspace(32010240), DataType::FLOAT32, 1024, 0, {1, 96}, {96, 1});
    b.view(2054144, input(hc_attn_base), DataType::FLOAT32, 96, 0, {1, 24}, {24, 1});
    b.view(2054272, input(hc_attn_scale), DataType::FLOAT32, 12, 0, {1, 3}, {3, 1});
    b.view(2054400, workspace(32060416), DataType::FLOAT32, 2048, 0, {96, 4}, {4, 1});
    b.view(2054528, workspace(32062464), DataType::FLOAT32, 2048, 0, {96, 4}, {4, 1});
    b.view(2054656, workspace(32064512), DataType::FLOAT32, 6144, 0, {96, 16}, {16, 1});
    b.arguments(2054784, {2053888, 2054016, 2054144, 2054272, 2054400, 2054528, 2054656}, {96, 96});

    // t32 _flash_attention_wvo_aic：完成计数、核入口、张量视图和实参。
    b.counter(32, 4, 116, 67108864, {28, 29, 29}, 2056576, {1408, 128, 1408});
    b.view(2055168, workspace(5124096), DataType::BFLOAT16, 6291456, 0, {96, 32768}, {32768, 1});
    b.view(2055296, input(window_cache), DataType::UINT8, 2230272, 0, {33, 128, 1, 528}, {67584, 528, 528, 1});
    b.view(2055424, input(window_indices), DataType::INT32, 49152, 0, {96, 128}, {128, 1});
    b.view(2055552, input(compressed_cache), DataType::UINT8, 302303232, 0, {16401, 64, 1, 288}, {18432, 288, 288, 1});
    b.view(2055680, input(topk_indices), DataType::INT32, 196608, 0, {96, 512}, {512, 1});
    b.view(2055808, input(attn_sink), DataType::FLOAT32, 256, 0, {64}, {1});
    b.view(2055936, input(rope_cos), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2056064, input(rope_sin), DataType::FLOAT32, 12288, 0, {96, 32}, {32, 1});
    b.view(2056192, workspace(32070656), DataType::FP8E4M3FN, 3145728, 0, {96, 32768}, {32768, 1});
    b.view(2056320, workspace(35216384), DataType::FP8E8M0, 98304, 0, {96, 1024}, {1024, 1});
    b.view(2056448, workspace(35314688), DataType::FLOAT32, 24576, 0, {96, 64}, {64, 1});
    b.arguments(2056576, {2055168, 2055296, 2055424, 2055552, 2055680, 2055808, 2055936, 2056064, 2056192, 2056320, 2056448}, {});

    // t33 _native_wv_o_hc_aic：完成计数、核入口、张量视图和实参。
    b.counter(33, 4, 212, 134217728, {30, 31, 31}, 2058752, {1792, 128, 1792});
    b.view(2056960, workspace(32070656), DataType::FP8E4M3FN, 3145728, 0, {96, 32768}, {32768, 1});
    b.view(2057088, workspace(35216384), DataType::FP8E8M0, 98304, 0, {96, 1024}, {1024, 1});
    b.view(2057216, input(wo_a), DataType::FP8E4M3FN, 33554432, 0, {8, 4096, 1024}, {4194304, 1024, 1});
    b.view(2057344, input(wo_a_scale), DataType::FP8E8M0, 1048576, 0, {8, 128, 1024}, {131072, 1024, 1});
    b.view(2057472, input(wo_b), DataType::FP8E4M3FN, 41943040, 0, {8192, 5120}, {5120, 1});
    b.view(2057600, input(wo_b_scale), DataType::FP8E8M0, 1310720, 0, {256, 5120}, {5120, 1});
    b.view(2057728, workspace(35339264), DataType::FP8E4M3FN, 786432, 0, {96, 8192}, {8192, 1});
    b.view(2057856, workspace(36125696), DataType::INT16, 24576, 0, {128, 96}, {96, 1});
    b.view(2057984, workspace(24145920), DataType::FLOAT32, 7864320, 0, {96, 4, 5120}, {20480, 5120, 1});
    b.view(2058112, workspace(32062464), DataType::FLOAT32, 2048, 0, {96, 4}, {4, 1});
    b.view(2058240, workspace(32064512), DataType::FLOAT32, 6144, 0, {96, 4, 4}, {16, 4, 1});
    b.view(2058368, input(attention_hidden), DataType::FLOAT32, 7864320, 0, {96, 4, 5120}, {20480, 5120, 1});
    b.view(2058496, input(hc_ffn_fn), DataType::FLOAT32, 1966080, 0, {24, 20480}, {20480, 1});
    b.view(2058624, workspace(36150272), DataType::FLOAT32, 393216, 0, {3072, 32}, {32, 1});
    b.arguments(2058752, {2056960, 2057088, 2057216, 2057344, 2057472, 2057600, 2057728, 2057856, 2057984, 2058112, 2058240, 2058368, 2058496, 2058624}, {});

    // t34 _ffn_owned_pair：完成计数、核入口、张量视图和实参。
    b.counter(34, 4, 260, 268435456, {0, 32, 0}, 2060544, {1408, 128, 1408});
    b.view(2059136, input(attention_hidden), DataType::FLOAT32, 7864320, 0, {96, 20480}, {20480, 1});
    b.view(2059264, workspace(32060416), DataType::FLOAT32, 2048, 0, {1, 384}, {384, 1});
    b.view(2059392, input(ffn_norm_weight), DataType::BFLOAT16, 10240, 0, {5120}, {1});
    b.view(2059520, input(ffn_input), DataType::BFLOAT16, 983040, 0, {96, 5120}, {5120, 1});
    b.view(2059648, input(x_mixed), DataType::BFLOAT16, 983040, 0, {96, 5120}, {5120, 1});
    b.view(2059776, workspace(36150272), DataType::FLOAT32, 393216, 0, {32, 3072}, {3072, 1});
    b.view(2059904, input(hc_ffn_scale), DataType::FLOAT32, 12, 0, {1, 3}, {3, 1});
    b.view(2060032, input(hc_ffn_base), DataType::FLOAT32, 96, 0, {1, 24}, {24, 1});
    b.view(2060160, input(next_pre_mix), DataType::FLOAT32, 1536, 0, {1, 384}, {384, 1});
    b.view(2060288, input(post_mix), DataType::FLOAT32, 1536, 0, {1, 384}, {384, 1});
    b.view(2060416, input(residual_mix), DataType::FLOAT32, 6144, 0, {1, 1536}, {1536, 1});
    b.arguments(2060544, {2059136, 2059264, 2059392, 2059520, 2059648, 2059776, 2059904, 2060032, 2060160, 2060288, 2060416}, {});

    // 分发项：任务、逻辑角色、日历位置、block 数、函数编号、参数、完成槽、等待表和附加记录偏移。
    b.dispatch(3, AIV0, 14784, 1, 0, 2033536, 0, 0, 1056);
    b.dispatch(5, AIV0, 14816, 1, 1, 2034688, 6, 0, 1096);
    b.dispatch(8, AIV0, 14848, 48, 2, 2036224, 1, 0, 1136);
    b.dispatch(10, AIC, 14880, 20, 3, 2037248, 1, 1184, 1200);
    b.dispatch(13, AIV0, 14912, 12, 4, 2038272, 1, 1248, 1264);
    b.dispatch(14, AIC, 14944, 16, 5, 2039680, 1, 1312, 1328);
    b.dispatch(14, AIV0, 14976, 16, 6, 2039680, 1, 1312, 1328);
    b.dispatch(14, AIV1, 15008, 16, 6, 2039680, 1, 1312, 1328);
    b.dispatch(15, AIC, 15040, 9, 11, 2040960, 6, 1376, 1392);
    b.dispatch(16, AIV0, 15072, 16, 12, 2042496, 2, 1440, 1488);
    b.dispatch(18, AIC, 15104, 8, 13, 2043904, 2, 1536, 1552);
    b.dispatch(18, AIV0, 15136, 8, 14, 2043904, 2, 1536, 1552);
    b.dispatch(18, AIV1, 15168, 8, 14, 2043904, 2, 1536, 1552);
    b.dispatch(19, AIC, 15200, 24, 15, 2045184, 3, 1600, 1616);
    b.dispatch(19, AIV0, 15232, 24, 16, 2045184, 3, 1600, 1616);
    b.dispatch(21, AIC, 15264, 32, 17, 2046848, 2, 1664, 1712);
    b.dispatch(21, AIV0, 15296, 32, 18, 2046848, 2, 1664, 1712);
    b.dispatch(21, AIV1, 15328, 32, 18, 2046848, 2, 1664, 1712);
    b.dispatch(22, AIV0, 15360, 64, 19, 2047872, 2, 1760, 1776);
    b.dispatch(23, AIC, 15392, 32, 20, 2048896, 3, 1824, 1872);
    b.dispatch(24, AIC, 15424, 8, 21, 2049920, 4, 1920, 1936);
    b.dispatch(25, AIV0, 15456, 12, 22, 2051072, 4, 1984, 2000);
    b.dispatch(26, AIV0, 15488, 64, 23, 2052096, 5, 0, 2040);
    b.dispatch(28, AIV0, 15520, 12, 24, 2052736, 7, 2080, 2096);
    b.dispatch(30, AIC, 15552, 8, 25, 2053504, 7, 2144, 2160);
    b.dispatch(31, AIV0, 15584, 12, 26, 2054784, 5, 2208, 2256);
    b.dispatch(32, AIC, 15616, 32, 27, 2056576, 4, 2304, 2352);
    b.dispatch(32, AIV0, 15648, 32, 28, 2056576, 4, 2304, 2352);
    b.dispatch(32, AIV1, 15680, 32, 28, 2056576, 4, 2304, 2352);
    b.dispatch(33, AIC, 15712, 32, 29, 2058752, 4, 2400, 2432);
    b.dispatch(33, AIV0, 15744, 32, 30, 2058752, 4, 2400, 2432);
    b.dispatch(33, AIV1, 15776, 32, 30, 2058752, 4, 2400, 2432);
    b.dispatch(34, AIV0, 15808, 48, 31, 2060544, 4, 2480, 2496);

    // 依赖等待：日历位置、逻辑通知槽、生产者和计数目标。
    // 区间边界等待
    b.completion_wait(14752, 4, 34, 260, 28);
    // t10 输入等待
    b.completion_wait(15968, 1, 8, 48, 24);
    // t13 输入等待
    b.completion_wait(16032, 1, 10, 68, 25);
    // t14 输入等待
    b.completion_wait(16096, 1, 13, 80, 26);
    // t15 输入等待
    b.completion_wait(16160, 1, 8, 48, 24);
    // t16 输入等待
    b.fused_wait(16224, 6, 2, 10);
    b.completion_wait(16240, 6, 15, 10, 24);
    b.completion_wait(16256, 6, 5, 10, 25);
    // t18 输入等待
    b.completion_wait(16320, 2, 16, 16, 24);
    // t19 输入等待
    b.completion_wait(16384, 1, 13, 80, 26);
    // t21 输入等待
    b.completion_wait(16448, 1, 14, 128, 27);
    b.completion_wait(16464, 2, 18, 40, 25);
    b.completion_wait(16480, 0, 3, 1, 24);
    // t22 输入等待
    b.completion_wait(16544, 2, 21, 136, 26);
    // t23 输入等待
    b.notify_wait(16608, 8, 2);
    b.completion_wait(16624, 2, 21, 136, 26);
    b.completion_wait(16640, 3, 19, 48, 24);
    // t24 输入等待
    b.completion_wait(16704, 1, 8, 48, 24);
    // t25 输入等待
    b.completion_wait(16768, 4, 24, 8, 24);
    // t28 输入等待
    b.completion_wait(16864, 5, 26, 64, 24);
    // t30 输入等待
    b.completion_wait(16928, 5, 26, 64, 24);
    // t31 输入等待
    b.fused_wait(16992, 7, 2, 20);
    b.completion_wait(17008, 7, 30, 20, 24);
    b.completion_wait(17024, 7, 28, 20, 25);
    // t32 输入等待
    b.completion_wait(17088, 3, 23, 80, 25);
    b.completion_wait(17104, 4, 25, 20, 25);
    b.completion_wait(17120, 2, 22, 200, 27);
    // t33 输入等待
    b.completion_wait(17184, 4, 32, 116, 26);
    b.completion_wait(17200, 5, 31, 76, 25);
    // t34 输入等待
    b.completion_wait(17264, 4, 33, 212, 27);
    b.extra(15840, {3, 3, -1, 0, 0, {384, 64, 384}});
    b.extra(15880, {5, 5, -1, 0, 0, {768, 64, 768}});
    b.extra(15920, {8, 8, -1, 0, 0, {1152, 128, 1152}});
    b.extra(15984, {10, 10, -1, 0, 0, {640, 64, 640}});
    b.extra(16048, {13, 13, -1, 0, 0, {640, 64, 640}});
    b.extra(16112, {14, 14, -1, 0, 0, {1024, 128, 1024}});
    b.extra(16176, {15, 15, -1, 0, 0, {896, 128, 896}});
    b.extra(16272, {16, 16, -1, 0, 0, {1152, 128, 1152}});
    b.extra(16336, {18, 18, -1, 0, 0, {1024, 128, 1024}});
    b.extra(16400, {19, 19, -1, 0, 0, {896, 128, 896}});
    b.extra(16496, {21, 21, -1, 0, 0, {1280, 128, 1280}});
    b.extra(16560, {22, 22, -1, 0, 0, {640, 128, 640}});
    b.extra(16656, {23, 23, -1, 0, 0, {640, 64, 640}});
    b.extra(16720, {24, 24, -1, 0, 0, {640, 64, 640}});
    b.extra(16784, {25, 25, -1, 0, 0, {768, 64, 768}});
    b.extra(16824, {26, 26, -1, 0, 0, {640, 64, 640}});
    b.extra(16880, {28, 28, -1, 0, 0, {256, 64, 256}});
    b.extra(16944, {30, 30, -1, 0, 0, {384, 64, 384}});
    b.extra(17040, {31, 31, -1, 0, 0, {896, 128, 896}});
    b.extra(17136, {32, 32, -1, 0, 0, {1408, 128, 1408}});
    b.extra(17216, {33, 33, -1, 0, 0, {1792, 128, 1792}});
    b.extra(17280, {34, 34, -1, 0, 0, {1408, 128, 1408}});

    // 簇内会合：AIC、AIV0、AIV1 的到达序号及领队角色。
    b.join(12448, {{2, 3, 3}, AIC});
    b.join(12464, {{2, 3, 3}, AIC});
    b.join(12480, {{2, 3, 3}, AIC});
    b.join(12496, {{2, 3, 3}, AIC});
    b.join(12512, {{2, 3, 3}, AIC});
    b.join(12528, {{2, 3, 3}, AIC});
    b.join(12544, {{2, 3, 3}, AIC});
    b.join(12560, {{2, 3, 3}, AIC});
    b.join(12576, {{2, 3, 3}, AIC});
    b.join(12592, {{2, 3, 3}, AIC});
    b.join(12608, {{2, 3, 3}, AIC});
    b.join(12624, {{3, 4, 4}, AIC});
    b.join(12640, {{3, 4, 4}, AIC});
    b.join(12656, {{2, 3, 3}, AIC});
    b.join(12672, {{3, 4, 0}, AIC});
    b.join(12688, {{3, 4, 0}, AIC});
    b.join(12704, {{2, 3, 3}, AIC});
    b.join(12720, {{2, 3, 3}, AIC});
    b.join(12736, {{2, 3, 0}, AIC});
    b.join(12752, {{2, 3, 0}, AIC});
    b.join(12768, {{2, 3, 0}, AIC});
    b.join(12784, {{3, 5, 0}, AIC});
    b.join(12800, {{3, 3, 0}, AIC});
    b.join(12816, {{2, 3, 0}, AIC});
    b.join(12832, {{3, 4, 0}, AIC});
    b.join(12848, {{3, 4, 0}, AIC});
    b.join(12864, {{3, 4, 0}, AIC});
    b.join(12880, {{3, 4, 0}, AIC});
    b.join(12896, {{3, 4, 0}, AIC});
    b.join(12912, {{3, 4, 0}, AIC});
    b.join(12928, {{3, 4, 0}, AIC});
    b.join(12944, {{3, 5, 0}, AIC});
    b.join(12960, {{4, 5, 0}, AIC});
    b.join(12976, {{4, 5, 0}, AIC});
    b.join(12992, {{3, 4, 0}, AIC});
    b.join(13008, {{3, 4, 0}, AIC});
    b.join(13024, {{3, 4, 0}, AIC});
    b.join(13040, {{3, 4, 0}, AIC});
    b.join(13056, {{3, 4, 0}, AIC});
    b.join(13072, {{3, 5, 0}, AIC});
    b.join(13088, {{2, 3, 3}, AIC});
    b.join(13104, {{3, 4, 4}, AIC});
    b.join(13120, {{3, 4, 4}, AIC});
    b.join(13136, {{3, 4, 4}, AIC});
    b.join(13152, {{3, 4, 4}, AIC});
    b.join(13168, {{3, 4, 4}, AIC});
    b.join(13184, {{3, 4, 4}, AIC});
    b.join(13200, {{3, 4, 4}, AIC});
    b.join(13216, {{3, 4, 5}, AIC});
    b.join(13232, {{3, 4, 5}, AIC});
    b.join(13248, {{3, 4, 5}, AIC});
    b.join(13264, {{4, 5, 6}, AIC});
    b.join(13280, {{4, 6, 5}, AIC});
    b.join(13296, {{4, 5, 6}, AIC});
    b.join(13312, {{4, 5, 5}, AIC});
    b.join(13328, {{4, 5, 5}, AIC});
    b.join(13344, {{4, 5, 5}, AIC});
    b.join(13360, {{4, 5, 5}, AIC});
    b.join(13376, {{4, 5, 5}, AIC});
    b.join(13392, {{4, 4, 6}, AIC});
    b.join(13408, {{4, 5, 5}, AIC});
    b.join(13424, {{4, 5, 5}, AIC});
    b.join(13440, {{3, 4, 4}, AIC});
    b.join(13456, {{3, 4, 4}, AIC});
    b.join(13472, {{4, 5, 5}, AIC});
    b.join(13488, {{4, 5, 5}, AIC});
    b.join(13504, {{4, 5, 5}, AIC});
    b.join(13520, {{4, 5, 5}, AIC});
    b.join(13536, {{4, 5, 4}, AIC});
    b.join(13552, {{4, 5, 5}, AIC});
    b.join(13568, {{5, 6, 5}, AIC});
    b.join(13584, {{4, 5, 4}, AIC});
    b.join(13600, {{4, 6, 5}, AIC});
    b.join(13616, {{5, 6, 5}, AIC});
    b.join(13632, {{4, 5, 4}, AIC});
    b.join(13648, {{4, 5, 4}, AIC});
    b.join(13664, {{4, 5, 4}, AIC});
    b.join(13680, {{4, 5, 4}, AIC});
    b.join(13696, {{4, 5, 4}, AIC});
    b.join(13712, {{4, 6, 6}, AIC});
    b.join(13728, {{6, 7, 7}, AIC});
    b.join(13744, {{5, 6, 7}, AIC});
    b.join(13760, {{6, 7, 8}, AIC});
    b.join(13776, {{5, 6, 7}, AIC});
    b.join(13792, {{6, 7, 7}, AIC});
    b.join(13808, {{6, 7, 7}, AIC});
    b.join(13824, {{5, 6, 7}, AIC});
    b.join(13840, {{6, 8, 7}, AIC});
    b.join(13856, {{6, 7, 7}, AIC});
    b.join(13872, {{6, 7, 7}, AIC});
    b.join(13888, {{6, 7, 8}, AIC});
    b.join(13904, {{6, 7, 7}, AIC});
    b.join(13920, {{6, 7, 7}, AIC});
    b.join(13936, {{6, 7, 7}, AIC});
    b.join(13952, {{5, 6, 6}, AIC});
    b.join(13968, {{6, 6, 8}, AIC});
    b.join(13984, {{6, 7, 7}, AIC});
    b.join(14000, {{6, 7, 7}, AIC});
    b.join(14016, {{5, 6, 6}, AIC});
    b.join(14032, {{6, 8, 8}, AIC});
    b.join(14048, {{6, 7, 6}, AIC});
    b.join(14064, {{6, 7, 7}, AIC});
    b.join(14080, {{7, 8, 7}, AIC});
    b.join(14096, {{6, 7, 6}, AIC});
    b.join(14112, {{6, 7, 6}, AIC});
    b.join(14128, {{7, 8, 7}, AIC});
    b.join(14144, {{6, 7, 6}, AIC});
    b.join(14160, {{6, 7, 6}, AIC});
    b.join(14176, {{6, 7, 6}, AIC});
    b.join(14192, {{6, 8, 7}, AIC});
    b.join(14208, {{6, 7, 7}, AIC});
    b.join(14224, {{6, 7, 6}, AIC});
    b.join(14240, {{7, 8, 8}, AIC});
    b.join(14256, {{7, 8, 8}, AIC});
    b.join(14272, {{7, 8, 8}, AIC});
    b.join(14288, {{6, 7, 8}, AIC});
    b.join(14304, {{7, 8, 9}, AIC});
    b.join(14320, {{7, 8, 8}, AIC});
    b.join(14336, {{7, 8, 8}, AIC});
    b.join(14352, {{7, 8, 8}, AIC});
    b.join(14368, {{7, 8, 8}, AIC});
    b.join(14384, {{7, 8, 9}, AIC});
    b.join(14400, {{7, 7, 9}, AIC});
    b.join(14416, {{7, 8, 8}, AIC});
    b.join(14432, {{7, 8, 7}, AIC});
    b.join(14448, {{7, 8, 7}, AIC});
    b.join(14464, {{6, 7, 7}, AIC});
    b.join(14480, {{8, 9, 8}, AIC});
    b.join(14496, {{7, 9, 8}, AIC});
    b.join(14512, {{7, 8, 8}, AIC});
    b.join(14528, {{6, 7, 8}, AIC});
    b.join(14544, {{6, 7, 8}, AIC});
    b.join(14560, {{7, 9, 9}, AIC});
    b.join(14576, {{7, 8, 7}, AIC});
    b.join(14592, {{7, 8, 8}, AIC});
    b.join(14608, {{6, 7, 7}, AIC});
    b.join(14624, {{7, 9, 8}, AIC});
    b.join(14640, {{8, 9, 8}, AIC});
    b.join(14656, {{7, 8, 7}, AIC});
    b.join(14672, {{7, 8, 8}, AIC});
    b.join(14688, {{7, 8, 7}, AIC});
    b.join(14704, {{7, 8, 7}, AIC});
    b.join(14720, {{7, 8, 8}, AIC});
    b.join(14736, {{7, 8, 7}, AIC});

    // 核区间：行表、分发表、入口等待、序号基数、出口等待。行数由成员表推导。
    b.range(0, {48, 0, 14784, 0, 0, 0, 0, 14752, 1, 4294967295u, 0, 0}, kAic0Range0);
    b.range(1, {144, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic1Range1);
    b.range(2, {240, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic2Range2);
    b.range(3, {336, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic3Range3);
    b.range(4, {432, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic4Range4);
    b.range(5, {528, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic5Range5);
    b.range(6, {640, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic6Range6);
    b.range(7, {752, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic7Range7);
    b.range(8, {864, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic8Range8);
    b.range(9, {976, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic9Range9);
    b.range(10, {1088, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic10Range10);
    b.range(11, {1200, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic11Range11);
    b.range(12, {1312, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic12Range12);
    b.range(13, {1424, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic13Range13);
    b.range(14, {1536, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic14Range14);
    b.range(15, {1648, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic15Range15);
    b.range(16, {1760, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic16Range16);
    b.range(17, {1872, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic17Range17);
    b.range(18, {1984, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic18Range18);
    b.range(19, {2096, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic19Range19);
    b.range(20, {2208, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic20Range20);
    b.range(21, {2320, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic21Range21);
    b.range(22, {2432, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic22Range22);
    b.range(23, {2544, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic23Range23);
    b.range(24, {2656, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic24Range24);
    b.range(25, {2768, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic25Range25);
    b.range(26, {2880, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic26Range26);
    b.range(27, {2992, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic27Range27);
    b.range(28, {3104, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic28Range28);
    b.range(29, {3216, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic29Range29);
    b.range(30, {3344, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic30Range30);
    b.range(31, {3472, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAic31Range31);
    b.range(32, {3584, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv0Range32);
    b.range(33, {3712, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv1Range33);
    b.range(34, {3840, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv2Range34);
    b.range(35, {3968, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv3Range35);
    b.range(36, {4096, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv4Range36);
    b.range(37, {4224, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv5Range37);
    b.range(38, {4352, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv6Range38);
    b.range(39, {4464, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv7Range39);
    b.range(40, {4592, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv8Range40);
    b.range(41, {4720, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv9Range41);
    b.range(42, {4864, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv10Range42);
    b.range(43, {5008, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv11Range43);
    b.range(44, {5136, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv12Range44);
    b.range(45, {5280, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv13Range45);
    b.range(46, {5392, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv14Range46);
    b.range(47, {5536, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv15Range47);
    b.range(48, {5664, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv16Range48);
    b.range(49, {5808, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv17Range49);
    b.range(50, {5952, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv18Range50);
    b.range(51, {6096, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv19Range51);
    b.range(52, {6240, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv20Range52);
    b.range(53, {6384, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv21Range53);
    b.range(54, {6512, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv22Range54);
    b.range(55, {6656, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv23Range55);
    b.range(56, {6784, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv24Range56);
    b.range(57, {6928, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv25Range57);
    b.range(58, {7056, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv26Range58);
    b.range(59, {7200, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv27Range59);
    b.range(60, {7328, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv28Range60);
    b.range(61, {7456, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv29Range61);
    b.range(62, {7584, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv30Range62);
    b.range(63, {7728, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv31Range63);
    b.range(64, {7872, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv32Range64);
    b.range(65, {8016, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv33Range65);
    b.range(66, {8160, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv34Range66);
    b.range(67, {8304, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv35Range67);
    b.range(68, {8448, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv36Range68);
    b.range(69, {8576, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv37Range69);
    b.range(70, {8704, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv38Range70);
    b.range(71, {8848, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv39Range71);
    b.range(72, {8976, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv40Range72);
    b.range(73, {9120, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv41Range73);
    b.range(74, {9248, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv42Range74);
    b.range(75, {9392, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv43Range75);
    b.range(76, {9536, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv44Range76);
    b.range(77, {9680, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv45Range77);
    b.range(78, {9824, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv46Range78);
    b.range(79, {9952, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv47Range79);
    b.range(80, {10080, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv48Range80);
    b.range(81, {10208, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv49Range81);
    b.range(82, {10368, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv50Range82);
    b.range(83, {10528, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv51Range83);
    b.range(84, {10672, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv52Range84);
    b.range(85, {10816, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv53Range85);
    b.range(86, {10960, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv54Range86);
    b.range(87, {11120, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv55Range87);
    b.range(88, {11264, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv56Range88);
    b.range(89, {11392, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv57Range89);
    b.range(90, {11536, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv58Range90);
    b.range(91, {11696, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv59Range91);
    b.range(92, {11840, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv60Range92);
    b.range(93, {12000, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv61Range93);
    b.range(94, {12144, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv62Range94);
    b.range(95, {12288, 0, 14784, 0, 0, 0, 0, 0, 0, 4294967295u, 0, 0}, kAiv63Range95);
    return b.finish();
}
}  // namespace lite
