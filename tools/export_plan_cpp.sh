#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
set -euo pipefail
[[ $# == 2 ]] || { echo '用法：export_plan_cpp.sh 训练模型.bin 输出.cpp' >&2; exit 2; }
[[ $2 == *.cpp && ! -d $2 ]] || { echo '输出需要是 .cpp 文件' >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd -P)
sdk=${ASCEND_HOME_PATH:?请加载 CANN 环境}
source "$root/tools/plan_includes.sh"
dir=$(mktemp -d "$(dirname "$2")/plan-export.XXXXXX")
trap 'rm -r "$dir"' EXIT
compiler=("$sdk/bin/bisheng" "--ld-path=$sdk/bin/ld.lld" -std=c++17 -O1 "${plan_includes[@]}"
          "$root/src/model_archive.cpp" "$root/tools/export_plan_cpp.cpp" -lstdc++)
"${compiler[@]}" -o "$dir/export"
"$dir/export" "$1" "$root/src/kernels/sources.tsv" "$dir/plan.cpp"
"${compiler[@]}" -DLITE_VERIFY_PLAN "$dir/plan.cpp" -o "$dir/verify"
"$dir/verify" "$1"
mv "$dir/plan.cpp" "$2"
