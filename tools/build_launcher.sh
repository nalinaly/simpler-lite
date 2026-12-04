#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
set -eu
: "${ASCEND_HOME_PATH:?请加载 CANN 环境}"
root=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$1"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -I"$ASCEND_HOME_PATH/include" \
    -I"$ASCEND_HOME_PATH/pkg_inc" -I"$ASCEND_HOME_PATH/pkg_inc/runtime" -I"$ASCEND_HOME_PATH/pkg_inc/runtime/runtime" \
    "$root/src/program.cpp" "$root/src/main.cpp" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o "$1/lite_run"
