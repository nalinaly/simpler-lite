// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#include "example.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using lite::check;

// 命令行进程独占这次 ACL 初始化，设备对象在 stream 和模型释放后退出。
struct AclSession {
    int device;
    explicit AclSession(int id) : device(id) {
        check(aclInit(nullptr), "aclInit");
        const auto status = aclrtSetDevice(device);
        if (status != ACL_SUCCESS) {
            aclFinalize();
            check(status, "aclrtSetDevice");
        }
    }
    ~AclSession() {
        aclrtResetDevice(device);
        aclFinalize();
    }
};

struct Context {
    aclrtStream stream{};
    std::vector<void *> buffers;
    ~Context() {
        if (stream) aclrtSynchronizeStream(stream);
        for (auto p : buffers) aclrtFree(p);
        if (stream) aclrtDestroyStream(stream);
    }
};
std::vector<uint8_t> load(const fs::path &path, size_t bytes) {
    if (fs::file_size(path) != bytes) throw std::runtime_error("文件大小错误 " + path.string());
    std::vector<uint8_t> v(bytes);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(v.data()), bytes))
        throw std::runtime_error("读取失败 " + path.string());
    return v;
}
int run(int argc, char **argv) {
    const bool example = argc >= 2 && std::string(argv[1]) == "--example";
    const auto decimal = [](const char *arg) {
        const std::string value(arg);
        return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
    };
    const bool archive = example ? (argc == 5 || (argc == 4 && !decimal(argv[3]))) : argc == 5;
    const int first = example ? 2 : 1;
    const int kernel = first + static_cast<int>(archive);
    if (example ? (argc != kernel + 1 && argc != kernel + 2) : argc != kernel + 3)
        throw std::invalid_argument("用法：lite_run --example MIX文件 [设备号] 或 lite_run MIX文件 输入目录 结果目录");
    const char *allocated = example && argc == kernel + 2 ? argv[kernel + 1] : std::getenv("TASK_DEVICE");
    std::string ids = allocated ? allocated : "";
    if (ids.empty() || ids.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("请指定一个设备号或设置单卡 TASK_DEVICE");
    fs::path data, out;
    if (!example) {
        data = argv[kernel + 1];
        out = argv[kernel + 2];
        fs::create_directories(out);
        std::ofstream(out / "TASK_DEVICE") << ids << "\n";
    }
    AclSession session(std::stoi(ids));
    Context ctx;
    check(aclrtCreateStream(&ctx.stream), "aclrtCreateStream");
    auto model = archive ? lite::Program(argv[first], argv[kernel]) : lite::Program(argv[kernel]);
    std::vector<std::vector<uint8_t>> initial;
    for (const auto &t : model.inputs()) {
        auto bytes = example ? lite::example_input(t) : load(data / "step1" / (std::string(t.name) + ".bin"), t.bytes);
        void *ptr = nullptr;
        check(aclrtMalloc(&ptr, t.bytes, ACL_MEM_MALLOC_HUGE_FIRST), "张量分配");
        ctx.buffers.push_back(ptr);
        check(aclrtMemcpy(ptr, t.bytes, bytes.data(), t.bytes, ACL_MEMCPY_HOST_TO_DEVICE), "张量上传");
        if (!example) initial.push_back(std::move(bytes));
    }
    model.prepare(ctx.buffers);
    if (example) {
        model.launch(ctx.stream);
        check(aclrtSynchronizeStreamWithTimeout(ctx.stream, 15000), "等待示例 MIX");
        auto lanes = model.results();
        for (const auto &lane : lanes)
            if (!lane.begin || lane.end < lane.begin) throw std::runtime_error("示例有未完成的执行核");
        for (size_t i = 0; i < model.inputs().size(); ++i)
            lite::check_example_output(model.inputs()[i], ctx.buffers[i]);
        std::cout << "设备 " << ids << "，单次 MIX 完成，" << lanes.size() << " 个核、六个输出和 Top512 校验通过\n";
        return 0;
    }
    auto restore = [&](int step) {
        for (size_t i = 0; i < model.inputs().size(); ++i) {
            const auto &t = model.inputs()[i];
            if (step == 1 && !t.writable && !t.dynamic) continue;
            if (step == 2 && !t.dynamic) continue;
            std::vector<uint8_t> next;
            if (step == 2) next = load(data / "step2" / (std::string(t.name) + ".bin"), t.bytes);
            check(aclrtMemcpy(ctx.buffers[i], t.bytes, step == 2 ? next.data() : initial[i].data(), t.bytes,
                              ACL_MEMCPY_HOST_TO_DEVICE),
                  "还原输入");
        }
    };
    auto verify = [&](int step) {
        for (size_t i = 0; i < model.inputs().size(); ++i) {
            const auto &t = model.inputs()[i];
            if (!t.writable) continue;
            auto gold =
                load(data / ("expected" + std::to_string(step)) / (std::string(t.name) + ".bin"), t.bytes);
            const bool cache = std::string(t.name).find("cache") != std::string::npos;
            size_t bytes = (step == 1 || cache) ? t.bytes : t.bytes / 96 * 52;
            std::vector<uint8_t> got(bytes);
            check(aclrtMemcpy(got.data(), bytes, ctx.buffers[i], bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                  "读取输出");
            auto mismatch = std::mismatch(got.begin(), got.end(), gold.begin());
            if (mismatch.first != got.end())
                throw std::runtime_error(std::string(t.name) + " 字节不一致，位置 " +
                                         std::to_string(mismatch.first - got.begin()));
        }
    };
    aclrtEvent begin{}, end{};
    check(aclrtCreateEvent(&begin), "创建事件");
    check(aclrtCreateEvent(&end), "创建事件");
    std::ofstream times(out / "timing.csv");
    times << "run,incore_us,mix_us,stream_us\n";
    for (int i = -2; i < 5; ++i) {
        restore(1);
        check(aclrtRecordEvent(begin, ctx.stream), "开始计时");
        model.launch(ctx.stream);
        check(aclrtRecordEvent(end, ctx.stream), "结束计时");
        check(aclrtSynchronizeStreamWithTimeout(ctx.stream, 15000), "等待 MIX");
        float ms = 0;
        check(aclrtEventElapsedTime(&ms, begin, end), "事件时间");
        auto lanes = model.results();
        uint64_t first = UINT64_MAX, last = 0, enter = UINT64_MAX, leave = 0;
        for (auto &lane : lanes) {
            if (!lane.begin || lane.end < lane.begin || lane.leave < lane.end)
                throw std::runtime_error("成员没有执行");
            first = std::min(first, lane.begin);
            last = std::max(last, lane.end);
            enter = std::min(enter, lane.enter);
            leave = std::max(leave, lane.leave);
        }
        if (i >= 0)
            times << i << "," << (last - first) / 1000.0 << "," << (leave - enter) / 1000.0 << ","
                  << ms * 1000 << "\n";
        if (i == 4) {
            verify(1);
            if (lanes[0].count) {
                std::ofstream trace(out / "members.csv");
                trace << "worker,task,block,start,end\n";
                for (size_t j = 0; j < lanes.size(); ++j) {
                    if (lanes[j].count > lite::max_rows) throw std::runtime_error("成员诊断记录越界");
                    for (size_t k = 0; k < lanes[j].count; ++k) {
                        auto &m = lanes[j].rows[k];
                        trace << j << "," << m.task << "," << m.block << "," << m.begin << "," << m.end
                              << "\n";
                    }
                }
            }
        }
    }
    restore(2);
    model.launch(ctx.stream);
    check(aclrtSynchronizeStreamWithTimeout(ctx.stream, 15000), "第二步");
    model.results();
    verify(2);
    check(aclrtDestroyEvent(end), "释放事件");
    check(aclrtDestroyEvent(begin), "释放事件");
    std::cout << "两步输出、Top512 和四份完整缓存通过逐字节校验\n";
    return 0;
}
int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
