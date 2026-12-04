// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#include "example.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace lite {
namespace {
constexpr int requests = 16;
constexpr int query_rows = 6;
constexpr int rows = requests * query_rows;
constexpr int history = 131072;
constexpr int page_rows = 64;
constexpr int pages_per_request = 1025;
constexpr int window = 128;
constexpr int topk = 512;

template <typename T, typename Value>
void write_values(std::vector<uint8_t> &data, size_t count, Value value) {
    if (data.size() != count * sizeof(T)) throw std::runtime_error("示例与张量容量不匹配");
    for (size_t i = 0; i < count; ++i) {
        T v = static_cast<T>(value(static_cast<int>(i)));
        std::memcpy(data.data() + i * sizeof(T), &v, sizeof(v));
    }
}

// 页 0 留空，每个请求分到连续的物理压缩页。
int first_slot(int request) { return (1 + request * pages_per_request) * page_rows; }
int window_slot(int row) { return (2 * (row / query_rows) + 1) * window + row % query_rows; }

template <typename T>
std::vector<T> download(const TensorSpec &tensor, const void *address) {
    std::vector<T> values(tensor.bytes / sizeof(T));
    check(aclrtMemcpy(values.data(), tensor.bytes, address, tensor.bytes, ACL_MEMCPY_DEVICE_TO_HOST), "读取示例结果");
    return values;
}
}  // namespace

std::vector<uint8_t> example_input(const TensorSpec &t) {
    std::vector<uint8_t> data(t.bytes);
    std::string_view n(t.name);
    if (n == "query_start_loc") {
        write_values<int32_t>(data, requests + 1, [](int i) { return i * query_rows; });
    } else if (n == "token_to_req_indices") {
        write_values<int32_t>(data, rows, [](int i) { return i / query_rows; });
    } else if (n == "position_ids") {
        write_values<int32_t>(data, rows, [](int i) { return history + i % query_rows; });
    } else if (n == "compressed_lens") {
        write_values<int32_t>(data, rows, [](int i) { return (history + i % query_rows + 1) / 2; });
    } else if (n == "index_block_table") {
        write_values<int32_t>(data, requests * pages_per_request, [](int i) { return i + 1; });
    } else if (n == "state_block_table") {
        write_values<int32_t>(data, requests, [](int i) { return i + 1; });
    } else if (n == "compressed_slots") {
        write_values<int64_t>(data, rows, [](int i) {
            int pos = history + i % query_rows;
            return pos % 2 ? first_slot(i / query_rows) + pos / 2 : -1;
        });
    } else if (n == "window_slots") {
        write_values<int64_t>(data, rows, window_slot);
    } else if (n == "window_indices") {
        write_values<int32_t>(data, rows * window, [](int i) { return window_slot(i / window) - window + 1 + i % window; });
    } else if (n == "rope_cos" || n == "compressed_rope_cos") {
        write_values<float>(data, rows * 32, [](int) { return 1.0f; });
    } else if (n == "window_cache" || n == "compressed_cache" || n == "index_cache") {
        // FP8/FP4 载荷为零，将每组的量化 scale 设为 1。
        const size_t payload = n == "window_cache" ? 512 : n == "compressed_cache" ? 256 : 4096;
        const size_t stride = n == "window_cache" ? 528 : n == "compressed_cache" ? 288 : 4352;
        for (size_t end = stride; end <= data.size(); end += stride)
            std::fill(data.begin() + end - stride + payload, data.begin() + end, n == "compressed_cache" ? 0x38 : 0x7f);
    } else if (n == "wq_a_scale" || n == "wq_b_scale" || n == "wkv_scale" || n == "index_wq_b_scale" ||
               n == "wo_a_scale" || n == "wo_b_scale") {
        std::fill(data.begin(), data.end(), 0x7f);
    } else if (t.writable && n != "state_cache") {
        // 输出初始值为 NaN 或 -1，以便检出遗漏的写回。
        std::fill(data.begin(), data.end(), 0xff);
    }
    return data;
}

void check_example_output(const TensorSpec &t, const void *address) {
    const std::string_view n(t.name);
    if (!t.writable || n.find("cache") != std::string_view::npos) return;
    bool valid = true;
    if (n == "ffn_input" || n == "x_mixed") {
        auto values = download<uint16_t>(t, address);
        valid = std::all_of(values.begin(), values.end(), [](uint16_t x) { return (x & 0x7fff) == 0; });
    } else if (n == "topk_indices") {
        auto v = download<int32_t>(t, address);
        for (int row = 0; row < rows && valid; ++row) {
            auto begin = v.begin() + row * topk;
            std::sort(begin, begin + topk);
            const int base = first_slot(row / query_rows);
            const int visible = (history + row % query_rows + 1) / 2;
            valid = *begin >= base && *(begin + topk - 1) < base + visible &&
                    std::adjacent_find(begin, begin + topk) == begin + topk;
        }
    } else {
        // 零投影产生 sigmoid(0) 和均匀的四路 Sinkhorn。
        const float expected = n == "next_pre_mix" ? 0.5f : n == "post_mix" ? 1.0f : n == "residual_mix" ? 0.25f : 0.0f;
        auto values = download<float>(t, address);
        valid = std::all_of(values.begin(), values.end(), [&](float v) { return std::abs(v - expected) < 1e-4f; });
    }
    if (!valid) throw std::runtime_error("示例校验失败 " + std::string(n));
}
}  // namespace lite
