// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#include "program.h"
#include <runtime/rt.h>
#include <rt_external_device.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace lite {
void check(int code, const char *operation) {
    if (code) throw std::runtime_error(std::string(operation) + " 返回 " + std::to_string(code));
}
namespace {
struct Header {
    char magic[8];
    uint64_t init_bytes, total_bytes, stats, error, stride, members;
    uint32_t inputs, patches, slots, reserved;
};
struct Relocation {
    uint32_t field, kind, index, offset;
};
static_assert(sizeof(Header) == 72 && sizeof(TensorSpec) == 80 && sizeof(Relocation) == 16);
void read(std::ifstream &s, void *data, size_t n) {
    if (!s.read(static_cast<char *>(data), n)) throw std::runtime_error("产物不完整");
}
bool fits(uint64_t limit, uint64_t pos, uint64_t n) { return pos <= limit && n <= limit - pos; }
struct Slot {
    aclrtCntNotify handle{};
    rtDevResInfo res{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, 0};
    bool mapped = false;
    uint64_t address{};
};
}  // namespace
struct Program::State {
    Header header{};
    std::vector<TensorSpec> inputs;
    std::vector<Relocation> patches;
    std::vector<uint8_t> image, elf;
    std::vector<Slot> slots;
    void *code{}, *workspace{};
    bool ready = false;
    aclrtStream active_stream{};
    bool submitted = false;
    void drain() {
        if (submitted) {
            check(aclrtSynchronizeStream(active_stream), "等待前一轮执行");
            submitted = false;
        }
    }
    ~State() {
        if (submitted && aclrtSynchronizeStream(active_stream) != ACL_SUCCESS) {
            // 设备异常时，映射和存储随 context 回收，禁止仍有在途核时提前归还。
            return;
        }
        if (code) rtDevBinaryUnRegister(code);
        if (workspace) aclrtFree(workspace);
        for (auto &s : slots) {
            if (s.mapped) rtReleaseDevResAddress(&s.res);
            if (s.handle) aclrtCntNotifyDestroy(s.handle);
        }
    }
};

Program::Program(const std::string &model, const std::string &file) : state_(std::make_unique<State>()) {
    auto &s = *state_;
    std::ifstream in(model, std::ios::binary);
    auto &h = s.header;
    read(in, &h, sizeof(h));
    if (memcmp(h.magic, "SLITEC01", 8) || !h.slots || h.slots > 2048 || h.inputs != 58 || h.members != 775 ||
        h.stride != sizeof(LaneResult) || h.init_bytes > h.total_bytes || h.total_bytes > UINT32_MAX ||
        !fits(h.init_bytes, h.stats, workers * sizeof(LaneResult)) || !fits(h.init_bytes, h.error, 8) ||
        h.patches > h.init_bytes / 8)
        throw std::runtime_error("不匹配的 C2A-full 模型包");
    s.inputs.resize(h.inputs);
    s.patches.resize(h.patches);
    s.image.resize(h.init_bytes);
    read(in, s.inputs.data(), s.inputs.size() * sizeof(TensorSpec));
    read(in, s.patches.data(), s.patches.size() * sizeof(Relocation));
    read(in, s.image.data(), s.image.size());
    for (const auto &tensor : s.inputs)
        if (!memchr(tensor.name, 0, sizeof(tensor.name)) || !tensor.bytes || tensor.writable > 1 ||
            tensor.dynamic > 1)
            throw std::runtime_error("无效的输入描述符");
    std::ifstream codefile(file, std::ios::binary | std::ios::ate);
    auto len = codefile.tellg();
    if (len <= 0 || len > UINT32_MAX) throw std::runtime_error("MIX ELF 无效");
    s.elf.resize(len);
    codefile.seekg(0);
    read(codefile, s.elf.data(), s.elf.size());
    rtDevBinary_t elf{RT_DEV_BINARY_MAGIC_ELF, 0, s.elf.data(), s.elf.size()};
    check(rtRegisterAllKernel(&elf, &s.code), "rtRegisterAllKernel");
    check(aclrtMalloc(&s.workspace, h.total_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace");
    s.slots.resize(h.slots);
    for (auto &slot : s.slots) {
        check(aclrtCntNotifyCreate(&slot.handle, 0), "aclrtCntNotifyCreate");
        check(aclrtCntNotifyGetId(slot.handle, &slot.res.resId), "aclrtCntNotifyGetId");
        uint32_t n = 0;
        rtDevResAddrInfo out{&slot.address, &n};
        check(rtGetDevResAddress(&slot.res, &out), "rtGetDevResAddress");
        slot.mapped = true;
        if (!slot.address || (slot.address & 31) || n < 4) throw std::runtime_error("无效 CntNotify 映射");
    }
}
Program::~Program() = default;
const std::vector<TensorSpec> &Program::inputs() const { return state_->inputs; }
void Program::prepare(const std::vector<void *> &buffers) {
    auto &s = *state_;
    if (buffers.size() != s.inputs.size() ||
        std::find(buffers.begin(), buffers.end(), nullptr) != buffers.end())
        throw std::invalid_argument("外部张量数量或地址无效");
    s.drain();
    s.ready = false;
    for (const auto &p : s.patches) {
        if (p.field % 8 || !fits(s.image.size(), p.field, 8)) throw std::runtime_error("重定位字段越界");
        uint64_t value;
        switch (p.kind) {
            case 0:
                if (p.index || p.offset >= s.header.total_bytes)
                    throw std::runtime_error("workspace 引用无效");
                value = reinterpret_cast<uint64_t>(s.workspace) + p.offset;
                break;
            case 1:
                if (p.offset >= s.inputs.at(p.index).bytes) throw std::runtime_error("输入引用越界");
                value = reinterpret_cast<uint64_t>(buffers.at(p.index)) + p.offset;
                break;
            case 2:
                if (p.offset >= 32) throw std::runtime_error("通知引用越界");
                value = s.slots.at(p.index).address + p.offset;
                break;
            default:
                throw std::runtime_error("未知重定位");
        }
        memcpy(s.image.data() + p.field, &value, 8);
    }
    check(aclrtMemcpy(s.workspace, s.header.total_bytes, s.image.data(), s.image.size(),
                      ACL_MEMCPY_HOST_TO_DEVICE),
          "上传日历");
    s.ready = true;
}
void Program::launch(aclrtStream stream) {
    auto &s = *state_;
    if (!s.ready) throw std::runtime_error("需要先绑定张量");
    if (s.submitted && s.active_stream != stream) s.drain();
    uint64_t arguments[] = {reinterpret_cast<uint64_t>(s.workspace), 0};
    rtArgsEx_t args{};
    args.args = arguments;
    args.argsSize = sizeof(arguments);
    rtTaskCfgInfo_t cfg{};
    cfg.schemMode = RT_SCHEM_MODE_BATCH;
    check(rtKernelLaunchWithHandleV2(s.code, 0, 32, &args, nullptr, stream, &cfg), "发射 C2A-full MIX");
    s.active_stream = stream;
    s.submitted = true;
}
std::vector<LaneResult> Program::results() const {
    auto &s = *state_;
    s.drain();
    auto *base = static_cast<uint8_t *>(s.workspace);
    uint64_t error = 0;
    check(aclrtMemcpy(&error, sizeof(error), base + s.header.error, sizeof(error), ACL_MEMCPY_DEVICE_TO_HOST),
          "读取状态");
    if (error) throw std::runtime_error("核内日历错误 " + std::to_string(error));
    std::vector<LaneResult> out(workers);
    check(aclrtMemcpy(out.data(), out.size() * sizeof(LaneResult), base + s.header.stats,
                      out.size() * sizeof(LaneResult), ACL_MEMCPY_DEVICE_TO_HOST),
          "读取核时间");
    return out;
}
}  // namespace lite
