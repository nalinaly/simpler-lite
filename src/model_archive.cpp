// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#include "model_plan.h"
#include "records.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace lite {
namespace {
struct Header {
    char magic[8];
    uint64_t init_bytes, total_bytes, stats, error, stride, members;
    uint32_t inputs, patches, slots, reserved;
};
static_assert(sizeof(Header) == 72 && sizeof(TensorSpec) == 80 && sizeof(Relocation) == 16);
void read(std::ifstream &in, void *data, size_t n) {
    if (!in.read(static_cast<char *>(data), n))
        throw std::runtime_error("模型包不完整");
}
} // namespace
ModelPlan load_model_archive(const std::string &file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    in.seekg(0);
    Header h{};
    read(in, &h, sizeof(h));
    if (std::memcmp(h.magic, "SLITEC02", 8))
        throw std::runtime_error("需要 SLITEC02 日历，请从对应的热 L2 重新导出");
    if (h.reserved || !h.slots || h.slots > 2048 || h.inputs != 58 ||
        h.members != 775 || h.stride != sizeof(LaneResult) || h.init_bytes > h.total_bytes ||
        h.total_bytes > UINT32_MAX || h.patches > h.init_bytes / 8 || h.stats > h.init_bytes ||
        workers * sizeof(LaneResult) > h.init_bytes - h.stats || h.error > h.init_bytes ||
        8 > h.init_bytes - h.error ||
        uint64_t(bytes) !=
            sizeof(h) + h.inputs * sizeof(TensorSpec) + h.patches * sizeof(Relocation) + h.init_bytes)
        throw std::runtime_error("不匹配的 C2A-full 模型包");
    ModelPlan p;
    p.workspace_bytes = h.total_bytes;
    p.stats = h.stats;
    p.error = h.error;
    p.members = h.members;
    p.slots = h.slots;
    p.inputs.resize(h.inputs);
    p.patches.resize(h.patches);
    p.image.resize(h.init_bytes);
    read(in, p.inputs.data(), p.inputs.size() * sizeof(TensorSpec));
    read(in, p.patches.data(), p.patches.size() * sizeof(Relocation));
    read(in, p.image.data(), p.image.size());
    for (const auto &v : p.inputs)
        if (!std::memchr(v.name, 0, sizeof(v.name)) || !v.bytes || v.writable > 1 || v.dynamic > 1)
            throw std::runtime_error("无效输入描述");
    return p;
}
} // namespace lite
