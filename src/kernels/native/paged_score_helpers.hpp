// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// 源自 DeepGEMM-Ascend fd5d22d85e，许可见 LICENSE.DeepGEMM。
#pragma once
#include "gemm_device.hpp"

namespace deep_gemm {

struct PagedMQARequestInfo {
    uint32_t q_token_start;
    uint32_t num_q_tokens;
    uint32_t context_len;
    uint32_t num_q_blocks;
};

__host_aicore__ constexpr uint32_t mqa_request_context_len(uint32_t q, uint32_t count, __gm__ uint32_t* context_lens) {
    return context_lens[q + count - 1];
}

template <uint32_t kNumQTokensPerBlock>
__aicore__ inline PagedMQARequestInfo make_paged_mqa_request(uint32_t q, uint32_t num_q_tokens,
                                                             __gm__ uint32_t* context_lens,
                                                             __gm__ uint32_t* indices) {
    uint32_t count = 1;
    while (q + count < num_q_tokens && indices[q + count] == indices[q])
        ++count;
    return {
        .q_token_start=q,
        .num_q_tokens=count,
        .context_len=mqa_request_context_len(q, count, context_lens),
        .num_q_blocks=ceil_div(count, kNumQTokensPerBlock),
    };
}

template <uint32_t kNumQTokensPerBlock, uint32_t SPLIT_KV, uint32_t kPageSizeValue, uint32_t kNumHeads>
struct PagedMQALogitsScheduler {
    static constexpr uint32_t kPageSize = kPageSizeValue;

    uint32_t num_q_tokens;
    __gm__ uint32_t* context_lens;
    __gm__ uint32_t* indices;
    __gm__ uint32_t* block_table;
    uint32_t block_table_row_stride;
    uint64_t kv_page_stride_bytes;
    uint32_t q_token_idx;
    uint32_t kv_token_idx;
    uint32_t end_q_token_idx;
    uint32_t end_kv_token_idx;
    PagedMQARequestInfo request;
    uint32_t current_q_block_idx = 0;

    __aicore__ PagedMQALogitsScheduler(
        uint32_t core_id, uint32_t num_q_tokens,
        __gm__ uint32_t* context_lens, __gm__ uint32_t* indices,
        __gm__ uint32_t* metadata, __gm__ uint32_t* block_table,
        uint32_t block_table_row_stride, uint64_t kv_page_stride_bytes
    ):
        num_q_tokens(num_q_tokens),
        context_lens(context_lens),
        indices(indices),
        block_table(block_table),
        block_table_row_stride(block_table_row_stride),
        kv_page_stride_bytes(kv_page_stride_bytes) {
        const uint32_t metadata_idx = core_id * 2;
        // Metadata KV offsets are in tokens, aligned to SPLIT_KV.
        q_token_idx = metadata[metadata_idx];
        kv_token_idx = metadata[metadata_idx + 1];
        end_q_token_idx = metadata[metadata_idx + 2];
        end_kv_token_idx = metadata[metadata_idx + 3];
        if (!done())
            request = make_paged_mqa_request<kNumQTokensPerBlock>(q_token_idx, num_q_tokens, context_lens, indices);
    }

    __aicore__ bool done() const {
        return q_token_idx >= num_q_tokens ||
               (q_token_idx == end_q_token_idx && kv_token_idx >= end_kv_token_idx);
    }
    __aicore__ bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_token_base, uint32_t& num_kv_splits) {
        while (!done()) {
            const uint32_t kv_token_end = request.q_token_start == end_q_token_idx ? end_kv_token_idx : request.context_len;
            if (current_q_block_idx == request.num_q_blocks) {
                current_q_block_idx = 0;
                kv_token_idx = kv_token_end;
            }
            if (kv_token_idx < kv_token_end) {
                q_block_idx = current_q_block_idx++;
                kv_token_base = kv_token_idx;
                num_kv_splits = ceil_div(kv_token_end - kv_token_idx, SPLIT_KV);
                return true;
            }
            if (request.q_token_start == end_q_token_idx)
                break;
            q_token_idx = request.q_token_start + request.num_q_tokens;
            kv_token_idx = 0;
            if (!done())
                request = make_paged_mqa_request<kNumQTokensPerBlock>(q_token_idx, num_q_tokens, context_lens, indices);
        }
        return false;
    }

    __aicore__ uint32_t get_q_base(uint32_t q_block_idx) const {
        return request.q_token_start + q_block_idx * kNumQTokensPerBlock;
    }
    __aicore__ uint32_t get_num_q_tokens_in_block(uint32_t q_block_idx) const {
        return min(kNumQTokensPerBlock, request.num_q_tokens - q_block_idx * kNumQTokensPerBlock);
    }
    __aicore__ bool has_multiple_q_blocks() const {
        return request.num_q_tokens > kNumQTokensPerBlock;
    }
    // KV token bounds use global query indices.
    __aicore__ uint32_t get_kv_token_begin(uint32_t) const {
        return 0;
    }
    __aicore__ uint32_t get_kv_token_end(uint32_t q_idx) const {
        return context_lens[q_idx];
    }
    // NOTES: SF strides are in int16_t elements, not bytes.
    __aicore__ uint32_t get_q_sf_stride() const {
        return num_q_tokens * kNumHeads;
    }
    __aicore__ uint32_t get_kv_token_offset(uint32_t kv_token_base, uint32_t split_idx) const {
        return kv_token_base + split_idx * SPLIT_KV;
    }
    __aicore__ uint32_t get_num_kv_block_tokens(uint32_t kv_token_base, uint32_t split_idx) const {
        const uint32_t offset = get_kv_token_offset(kv_token_base, split_idx);
        return offset < request.context_len ? min(SPLIT_KV, request.context_len - offset) : 0;
    }
    __aicore__ uint32_t get_physical_page(uint32_t kv_token_base, uint32_t split_idx, uint32_t compact_page) const {
        const uint32_t logical_page_idx = get_kv_token_offset(kv_token_base, split_idx) / kPageSize + compact_page;
        return block_table[static_cast<uint64_t>(request.q_token_start) * block_table_row_stride +
                           logical_page_idx];
    }
    // Adjacent logical pages start at the smaller physical page; AIV restores reversed pairs.
    __aicore__ uint32_t get_physical_page_batch(uint32_t kv_token_base, uint32_t split_idx, uint32_t compact_page,
                                                uint32_t num_pages, uint32_t& first_page,
                                                uint32_t& page_gap) const {
        const uint32_t num_batch = min(2u, num_pages - compact_page);
        const uint32_t page0 = get_physical_page(kv_token_base, split_idx, compact_page);
        const uint32_t page1 = num_batch == 2 ? get_physical_page(kv_token_base, split_idx, compact_page + 1) : page0;
        first_page = min(page0, page1);
        page_gap = page0 > page1 ? page0 - page1 : page1 - page0;
        return num_batch;
    }
    __aicore__ uint64_t get_kv_page_offset_bytes(uint32_t physical_page) const {
        return physical_page * kv_page_stride_bytes;
    }
};

} // namespace deep_gemm
namespace deep_gemm {
using namespace __cce_simd;

// Pack SF into 16-token L0B_MX fragments.
__simd_vf__ inline void vf_mqa_logits_pack_scales(__ubuf__ int16_t* scales, uint32_t num_elems) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_int16_t lane, low, high, pair, bits;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(bits, static_cast<int16_t>(FRAC_MN - 1));
    asc_and(low, lane, bits, mask);
    asc_shiftleft_scalar(low, low, 1, mask);
    asc_duplicate_scalar(bits, static_cast<int16_t>(FRAC_MN));
    asc_and(pair, lane, bits, mask);
    asc_shiftright_scalar(pair, pair, __builtin_ctz(FRAC_MN), mask);
    asc_duplicate_scalar(bits, static_cast<int16_t>(-2 * FRAC_MN));
    asc_and(high, lane, bits, mask);
    asc_add(low, low, pair, mask);
    asc_add(low, low, high, mask);
    for (uint32_t offset = 0; offset < num_elems; offset += asc_get_vf_len() / sizeof(int16_t)) {
        vector_int16_t src, dst;
        asc_loadalign(src, scales + offset);
        asc_gather(dst, src, reinterpret_cast<vector_uint16_t&>(low));
        asc_storealign(scales + offset, dst, mask);
    }
}

// MTE3 requires a 32B-aligned UB source.
constexpr uint32_t kLogitsAlignElems = 32 / sizeof(bfloat16_t);

// Align the row head for MTE3.
__simd_vf__ inline void vf_mqa_logits_stage_head(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src) {
    vector_load_unalign desc;
    asc_loadunalign_pre(desc, src);
    vector_bfloat16_t v;
    asc_loadunalign(v, desc, src);
    asc_storealign(dst, v, asc_create_mask_b16(PAT_ALL));
}

// Restore logical page order.
// PAGE64 swaps vector halves; PAGE128 swaps vector destinations.
template <uint32_t kPageSize>
__simd_callee__ inline void vf_mqa_logits_store_bf16(
    __ubuf__ bfloat16_t* dst, vector_bfloat16_t src,
    uint32_t reversed_pairs, uint32_t vec_idx
) {
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    if constexpr (kPageSize == 128) {
        const uint32_t reversed = (reversed_pairs >> (vec_idx >> 1)) & 1u;
        dst += (vec_idx ^ reversed) * kNumElemsPerVecReg;
    } else {
        dst += vec_idx * kNumElemsPerVecReg;
    }
    if constexpr (kPageSize == 64) {
        vector_bfloat16_t low, high, swapped, unused;
        asc_intlv(low, high, src, src);
        asc_deintlv(swapped, unused, high, low);
        uint32_t num_swap_elems = ((reversed_pairs >> vec_idx) & 1u) * kNumElemsPerVecReg;
        asc_select(src, swapped, src, asc_update_mask_b16(num_swap_elems));
    }
    static_assert(kPageSize == 0 or kPageSize == 64 or kPageSize == 128);
    asc_storealign(dst, src, asc_create_mask_b16(PAT_ALL));
}

template <uint32_t kPageSize, uint32_t kNumElems, uint32_t kNumHeads, uint32_t SPLIT_KV, uint32_t kNumQueries>
__simd_vf__ inline void vf_mqa_logits_reduce(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights,
    __ubuf__ bfloat16_t* line,
    uint32_t q_token_idx, uint32_t q_idx,
    uint32_t reversed_pairs
) {
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t kNumVecRegs = kNumElems / kNumElemsPerVecReg;
    static_assert(kNumElems % kNumElemsPerVecReg == 0 and kNumVecRegs >= 1 and kNumVecRegs <= 4);
    static_assert((kNumQueries == 1 or kNumQueries == 2) and (SPLIT_KV == 256 or SPLIT_KV == 512));
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t sum[kNumVecRegs][kNumQueries];
    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kNumQueries; ++ query_idx)
            asc_duplicate_scalar(sum[vec_idx][query_idx], static_cast<bfloat16_t>(0), mask);
    }

    const uint32_t qh0 = q_token_idx * kNumHeads;
    const uint32_t qh1 = qh0 + kNumHeads;
    auto weight_ptr_0 = weights + q_idx * aligned(kNumHeads, kLogitsAlignElems);
    auto weight_ptr_1 = weight_ptr_0 + aligned(kNumHeads, kLogitsAlignElems);
    auto score_ptr_0 = score + qh0 * kNumElems;
    auto score_ptr_1 = score + qh1 * kNumElems;
    #pragma unroll 2
    for (uint32_t h = 0; h < kNumHeads; ++ h) {
        vector_bfloat16_t w0, w1;
        asc_loadalign_brc_postupdate(w0, weight_ptr_0, 1);
        if constexpr (kNumQueries == 2)
            asc_loadalign_brc_postupdate(w1, weight_ptr_1, 1);
        #pragma unroll
        for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
            vector_bfloat16_t score_0, score_1;
            asc_loadalign_postupdate(score_0, score_ptr_0, kNumElemsPerVecReg);
            asc_mula(sum[vec_idx][0], score_0, w0, mask);
            if constexpr (kNumQueries == 2) {
                asc_loadalign_postupdate(score_1, score_ptr_1, kNumElemsPerVecReg);
                asc_mula(sum[vec_idx][1], score_1, w1, mask);
            }
        }
    }

    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
        if constexpr (kPageSize == 64 and kNumQueries == 2) {
            vector_bfloat16_t low, high, swapped0, swapped1;
            asc_intlv(low, high, sum[vec_idx][0], sum[vec_idx][1]);
            asc_deintlv(swapped0, swapped1, high, low);
            uint32_t num_swap_elems = ((reversed_pairs >> vec_idx) & 1u) * kNumElemsPerVecReg;
            const auto swap_mask = asc_update_mask_b16(num_swap_elems);
            asc_select(sum[vec_idx][0], swapped0, sum[vec_idx][0], swap_mask);
            asc_select(sum[vec_idx][1], swapped1, sum[vec_idx][1], swap_mask);
            asc_storealign(line + vec_idx * kNumElemsPerVecReg, sum[vec_idx][0], mask);
            asc_storealign(line + SPLIT_KV + vec_idx * kNumElemsPerVecReg, sum[vec_idx][1], mask);
        } else {
            #pragma unroll
            for (uint32_t query_idx = 0; query_idx < kNumQueries; ++ query_idx)
                vf_mqa_logits_store_bf16<kPageSize>(
                    line + query_idx * SPLIT_KV, sum[vec_idx][query_idx], reversed_pairs, vec_idx);
        }
    }
}

template <uint32_t kPageSize, uint32_t kNumQTokensPerTile, uint32_t kNumHeads, uint32_t SPLIT_KV>
__aicore__ inline uint32_t mqa_logits_reduce_queries(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weight,
    __ubuf__ bfloat16_t* line,
    uint32_t q_token_idx,
    uint32_t num_q_tokens_in_tile, uint32_t issued_n,
    uint32_t reversed_pairs
) {
    uint32_t num_reduced_queries = 1;
    const auto reduce = [&](auto num_elems) __aicore__ {
        constexpr uint32_t kNumElems = decltype(num_elems)::value;
        if constexpr (kNumQTokensPerTile >= 2) {
            if (q_token_idx + 1 < kNumQTokensPerTile and q_token_idx + 1 < num_q_tokens_in_tile) {
                vf_mqa_logits_reduce<kPageSize, kNumElems, kNumHeads, SPLIT_KV, 2>(
                    score, weight, line, q_token_idx, q_token_idx, reversed_pairs);
                num_reduced_queries = 2;
                return;
            }
        }
        vf_mqa_logits_reduce<kPageSize, kNumElems, kNumHeads, SPLIT_KV, 1>(
            score, weight, line, q_token_idx, q_token_idx, reversed_pairs);
    };
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    switch (issued_n / kNumElemsPerVecReg) {
        case 1: reduce(std::integral_constant<uint32_t, kNumElemsPerVecReg>{}); break;
        case 2: reduce(std::integral_constant<uint32_t, 2 * kNumElemsPerVecReg>{}); break;
        case 3: reduce(std::integral_constant<uint32_t, 3 * kNumElemsPerVecReg>{}); break;
        case 4: reduce(std::integral_constant<uint32_t, 4 * kNumElemsPerVecReg>{}); break;
        default: ascendc_assert(false, "Unsupported issued_n for MQA logits reduction");
    }
    return num_reduced_queries;
}


}  // namespace deep_gemm
