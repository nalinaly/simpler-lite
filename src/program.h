// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "records.h"

namespace lite {
struct TensorSpec {
    char name[64];
    uint64_t bytes;
    uint32_t writable, dynamic;
};
void check(int code, const char *operation);
class Program {
   public:
    Program(const std::string &model, const std::string &elf);
    ~Program();
    Program(const Program &) = delete;
    Program &operator=(const Program &) = delete;
    const std::vector<TensorSpec> &inputs() const;
    void prepare(const std::vector<void *> &device_buffers);
    void launch(aclrtStream stream);
    std::vector<LaneResult> results() const;

   private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace lite
