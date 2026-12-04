#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
set -euo pipefail
sdk=${ASCEND_HOME_PATH:?请加载 CANN 环境}
root=$(cd "$(dirname "$0")/.." && pwd -P)
out=${1:?需要输出目录}
source "$root/tools/plan_includes.sh"
plan=${2:-"$root/model/c2a_128k_plan.cpp"}
mkdir -p "$out"
tmp=$(mktemp -d "$out/launcher.XXXXXX")
trap 'rm -r "$tmp"' EXIT
"$sdk/bin/bisheng" --ld-path="$sdk/bin/ld.lld" -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations \
    -I"$sdk/include" -I"$sdk/pkg_inc" -I"$sdk/pkg_inc/runtime" -I"$sdk/pkg_inc/runtime/runtime" \
    "${plan_includes[@]}" "$plan" "$root/src/model_archive.cpp" "$root/src/program.cpp" "$root/src/main.cpp" "$root/src/example.cpp" \
    -L"$sdk/lib64" -lascendcl -lruntime -lstdc++ -o "$tmp/lite_run"
mv "$tmp/lite_run" "$out/lite_run"
