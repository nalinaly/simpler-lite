// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#pragma once
#include <cstdint>

// 每核独占一行，时间戳均为设备 SYS_CNT。逐成员记录只由诊断镜像写入。
namespace lite {
constexpr unsigned workers = 96;
constexpr unsigned max_rows = 32;
struct Member {
    uint32_t task, block;
    uint64_t begin, end;
};
struct alignas(64) LaneResult {
    uint64_t enter, begin, end, leave;
    uint32_t count;
    Member rows[max_rows];
};
}  // namespace lite
