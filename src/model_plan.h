// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace lite {
struct TensorSpec {
    char name[64];
    uint64_t bytes;
    uint32_t writable, dynamic;
};
enum class AddressKind : uint32_t { Workspace, Input, Notify };
struct Relocation {
    uint32_t field;
    AddressKind kind;
    uint32_t index, offset;
};
struct ModelPlan {
    uint64_t workspace_bytes{}, stats{}, error{};
    uint32_t members{}, slots{};
    std::vector<TensorSpec> inputs;
    std::vector<Relocation> patches;
    std::vector<uint8_t> image;
};

ModelPlan make_c2a_128k_plan();
// 维护工具和持有同版模型的调用方可以显式读取 SLITEC02。
ModelPlan load_model_archive(const std::string &file);
} // namespace lite
