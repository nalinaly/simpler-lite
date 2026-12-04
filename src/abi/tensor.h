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

enum class DataType : uint8_t {
    FLOAT32,  // 4 bytes
    FLOAT16,  // 2 bytes
    INT32,    // 4 bytes
    INT16,    // 2 bytes
    INT8,     // 1 byte
    UINT8,    // 1 byte
    BFLOAT16, // 2 bytes
    INT64,    // 8 bytes
    UINT64,   // 8 bytes
    UINT16,   // 2 bytes
    UINT32,   // 4 bytes
    BOOL,     // 1 byte (stored as 1/0 in uint64_t slot)
    // MX block-scale dtypes — A5 only (consumed by the A5-only pto.tquant.mx /
    // tmatmul.mx ops). Host transfer itself is arch-agnostic (1 byte/element).
    FP8E4M3FN, // 1 byte — MXFP8 E4M3FN (A5 only)
    FP8E8M0,   // 1 byte — MXFP8 E8M0 shared exponent (A5 only)
    FP4E2M1,   // 1 byte — MXFP4 E2M1, 2 values packed (torch float4_e2m1fn_x2) (A5 only)
    FP8E5M2,   // 1 byte — MXFP8 E5M2 (A5 only)
    DATA_TYPE_NUM,
};

enum class AddressSpace : uint8_t { HOST = 0, DEVICE = 1 };
inline constexpr uint32_t MAX_TENSOR_DIMS = 5;
namespace simpler::hbg {
// 业务入口读取的张量视图；地址绑定在 Host 完成。
struct alignas(64) Tensor {
    struct Buffer {
        uint64_t addr, size;
    } buffer;
    uint64_t owner_task_id;
    uint64_t start_offset;
    int32_t version;
    uint8_t ndims;
    DataType dtype;
    bool manual_dep, is_contiguous;
    AddressSpace address_space;
    uint32_t shapes[MAX_TENSOR_DIMS];
    uint64_t extent_elem_cache;
    uint32_t strides[MAX_TENSOR_DIMS];
};
static_assert(sizeof(Tensor) == 128 && offsetof(Tensor, buffer) == 0 && offsetof(Tensor, start_offset) == 24);
static_assert(offsetof(Tensor, shapes) == 44 && offsetof(Tensor, extent_elem_cache) == 64 &&
              offsetof(Tensor, strides) == 72);
}
using Tensor = simpler::hbg::Tensor;
