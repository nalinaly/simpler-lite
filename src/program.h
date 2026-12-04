// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "records.h"
#include "model_plan.h"

namespace lite {
void check(int code, const char *operation);
class Program {
   public:
    explicit Program(const std::string &elf);
    Program(const std::string &model, const std::string &elf);
    ~Program();
    Program(const Program &) = delete;
    Program &operator=(const Program &) = delete;
    const std::vector<TensorSpec> &inputs() const;
    void prepare(const std::vector<void *> &device_buffers);
    void launch(aclrtStream stream);
    std::vector<LaneResult> results() const;

   private:
    Program(ModelPlan plan, const std::string &elf);
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace lite
