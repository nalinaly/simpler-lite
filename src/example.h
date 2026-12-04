// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
#pragma once
#include "program.h"

namespace lite {
std::vector<uint8_t> example_input(const TensorSpec &tensor);
void check_example_output(const TensorSpec &tensor, const void *address);
}  // namespace lite
