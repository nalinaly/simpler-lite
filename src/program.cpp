// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#include "program.h"
#include <runtime/rt.h>
#include <rt_external_device.h>
#include <algorithm>
#include <utility>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace lite {
void check(int code, const char *operation) {
    if (code) throw std::runtime_error(std::string(operation) + " 返回 " + std::to_string(code));
}
namespace {
bool fits(uint64_t limit, uint64_t pos, uint64_t n) { return pos <= limit && n <= limit - pos; }
struct Slot {
    aclrtCntNotify handle{};
    rtDevResInfo res{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, 0};
    bool mapped = false;
    uint64_t address{};
};
}  // namespace
struct Program::State {
    ModelPlan plan;
    std::vector<uint8_t> elf;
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

Program::Program(const std::string &file) : Program(make_c2a_128k_plan(), file) {}
Program::Program(const std::string &model, const std::string &file) : Program(load_model_archive(model), file) {}
Program::Program(ModelPlan plan, const std::string &file) : state_(std::make_unique<State>()) {
    auto &s = *state_;
    s.plan = std::move(plan);
    std::ifstream codefile(file, std::ios::binary | std::ios::ate);
    auto len = codefile.tellg();
    if (len <= 0 || len > UINT32_MAX) throw std::runtime_error("MIX ELF 无效");
    s.elf.resize(len);
    codefile.seekg(0);
    if (!codefile.read(reinterpret_cast<char *>(s.elf.data()), len)) throw std::runtime_error("读取 MIX ELF 失败");
    rtDevBinary_t elf{RT_DEV_BINARY_MAGIC_ELF, 0, s.elf.data(), s.elf.size()};
    check(rtRegisterAllKernel(&elf, &s.code), "rtRegisterAllKernel");
    check(aclrtMalloc(&s.workspace, s.plan.workspace_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace");
    s.slots.resize(s.plan.slots);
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
const std::vector<TensorSpec> &Program::inputs() const { return state_->plan.inputs; }
void Program::prepare(const std::vector<void *> &buffers) {
    auto &s = *state_;
    if (buffers.size() != s.plan.inputs.size() ||
        std::find(buffers.begin(), buffers.end(), nullptr) != buffers.end())
        throw std::invalid_argument("外部张量数量或地址无效");
    s.drain();
    s.ready = false;
    for (const auto &p : s.plan.patches) {
        if (p.field % 8 || !fits(s.plan.image.size(), p.field, 8)) throw std::runtime_error("重定位字段越界");
        uint64_t value;
        switch (p.kind) {
            case AddressKind::Workspace:
                if (p.index || p.offset >= s.plan.workspace_bytes)
                    throw std::runtime_error("workspace 引用无效");
                value = reinterpret_cast<uint64_t>(s.workspace) + p.offset;
                break;
            case AddressKind::Input:
                if (p.offset >= s.plan.inputs.at(p.index).bytes) throw std::runtime_error("输入引用越界");
                value = reinterpret_cast<uint64_t>(buffers.at(p.index)) + p.offset;
                break;
            case AddressKind::Notify:
                if (p.offset >= 32) throw std::runtime_error("通知引用越界");
                value = s.slots.at(p.index).address + p.offset;
                break;
            default:
                throw std::runtime_error("未知重定位");
        }
        memcpy(s.plan.image.data() + p.field, &value, 8);
    }
    check(aclrtMemcpy(s.workspace, s.plan.workspace_bytes, s.plan.image.data(), s.plan.image.size(),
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
    check(aclrtMemcpy(&error, sizeof(error), base + s.plan.error, sizeof(error), ACL_MEMCPY_DEVICE_TO_HOST),
          "读取状态");
    if (error) throw std::runtime_error("核内日历错误 " + std::to_string(error));
    std::vector<LaneResult> out(workers);
    check(aclrtMemcpy(out.data(), out.size() * sizeof(LaneResult), base + s.plan.stats,
                      out.size() * sizeof(LaneResult), ACL_MEMCPY_DEVICE_TO_HOST),
          "读取核时间");
    return out;
}
}  // namespace lite
