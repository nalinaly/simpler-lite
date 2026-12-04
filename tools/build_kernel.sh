#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
set -euo pipefail
shopt -s nullglob
root=$(cd "$(dirname "$0")/.." && pwd -P)
sdk=${ASCEND_HOME_PATH:?请先加载 CANN 环境}
out=${1:?需要输出目录}
jobs=${2:-6}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo '并发数必须是正整数' >&2; exit 2; }
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
work=$(mktemp -d "$out/objects.XXXXXX")
kernels="$root/src/kernels"
simpler="$root/third_party/simpler/src"
hbg="$simpler/a5/runtime/host_build_graph"
pto="$root/third_party/pto-isa/include"
tools="$sdk/bin"
inc=("-I$hbg/runtime" "-I$pto" "-I$pto/pto" "-I$simpler/a5/platform/onboard/aicore"
     "-I$simpler/a5/platform/include" "-I$simpler/common/platform/include" "-I$simpler/common/task_interface"
     "-I$simpler/common" "-I$hbg/aicore" "-I$hbg/common" "-I$simpler/a5/runtime" "-I$simpler/common/host_build_graph"
     "-I$root/third_party/DeepGEMM-Ascend/deep_gemm/include" "-I$sdk/asc" "-I$sdk/asc/include"
     "-I$sdk/asc/include/basic_api" "-I$sdk/include")
flags=(-c -O3 -g -x cce -Wall -std=c++17 --cce-aicore-only -mllvm -cce-aicore-stack-size=0x8000
       -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=false
       -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false
       -fno-jump-tables -ffunction-sections -fdata-sections)
declare -A arch=([aic]=cube [aiv]=vec)

compile_member() {
    local id=$1 role=$2 src=$3 vf=$4 dir="$work/$1"
    local i helper obj
    mkdir -p "$dir"
    "$tools/ccec" "${flags[@]}" "--cce-aicore-arch=dav-c310-${arch[$role]}" -DMEMORY_BASE \
        -mllvm -cce-vf-aa-between-iters=true -fomit-frame-pointer -DASCENDC_DUMP=0 \
        "-Dkernel_entry=c2a_member_$id" "-Dg_tilingKey=c2a_key_$id" "${inc[@]}" "$kernels/$src" -o "$dir/member.o"
    printf '%s\n' "$dir/member.o" > "$dir/objects.list"
    if [[ $vf != - ]]; then
        local ir=("$kernels/$vf"/*.ll)
        (( ${#ir[@]} )) || { echo "$vf 缺少 LLVM IR"; return 1; }
        # 保持上游按向量函数编号链接的顺序。
        for ((i=0; i<${#ir[@]}; ++i)); do
            helper="${ir[0]%_*}_$i.ll"
            obj="$dir/${helper##*/}.o"
            "$tools/bisheng" --cce-aicore-arch=dav-c310-vec --cce-aicore-only -O2 --cce-generic-addrspace=off \
                -cce-bitcode-is-aicore -Wno-override-module -dc --cce-long-scbz=true \
                -mllvm -cce-dyn-kernel-stack-size=true -c -x ir "$helper" -o "$obj"
            printf '%s\n' "$obj" >> "$dir/objects.list"
        done
    fi
}

pids=()
logs=()
wait_batch() {
    local i failed=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            tail -20 "${logs[$i]}" >&2
            echo "完整日志 ${logs[$i]}" >&2
            failed=1
        fi
    done
    pids=()
    logs=()
    return "$failed"
}

for role in aic aiv; do
    mkdir -p "$work/$role"
    printf '#include "cce_aicore_intrinsics.h"\n#include <stdint.h>\n' > "$work/$role/members.h"
    : > "$work/$role/cases"
    : > "$work/$role/ids"
done
while read -r id role impl name source vf; do
    [[ $id == \#* || -z $id ]] && continue
    if [[ $id == "$impl" ]]; then
        compile_member "$id" "$role" "$source" "$vf" > "$work/$id.log" 2>&1 &
        pids+=("$!")
        logs+=("$work/$id.log")
        printf 'extern "C" __aicore__ void c2a_member_%s(__gm__ int64_t*);\n' "$id" >> "$work/$role/members.h"
        echo "$id" >> "$work/$role/ids"
        if (( ${#pids[@]} >= jobs )); then wait_batch; fi
    fi
    printf '    case %s: c2a_member_%s(args); return;\n' "$id" "$impl" >> "$work/$role/cases"
done < "$kernels/sources.tsv"
wait_batch

for role in aic aiv; do
    dir="$work/$role"
    {
        echo 'static inline __aicore__ void run_member(unsigned id, __gm__ int64_t *args) {'
        echo '    switch (id) {'
        cat "$dir/cases"
        printf '    default: trap();\n    }\n}\n'
    } >> "$dir/members.h"
    objects=()
    while read -r id; do
        mapfile -t part < "$work/$id/objects.list"
        objects+=("${part[@]}")
    done < "$dir/ids"
    for trace in 0 1; do
        "$tools/ccec" "${flags[@]}" "--cce-aicore-arch=dav-c310-${arch[$role]}" "-DLITE_TRACE=$trace" \
            "-I$dir" "${inc[@]}" "$root/src/mix_entry.cpp" -o "$dir/entry$trace.o" > "$dir/entry$trace.log" 2>&1 || {
                tail -20 "$dir/entry$trace.log" >&2; exit 1;
            }
        "$tools/ld.lld" -r "$dir/entry$trace.o" "${objects[@]}" -o "$dir/role$trace.o"
        "$tools/llvm-objcopy" --keep-global-symbol "c2a_full_0_mix_$role" "$dir/role$trace.o" "$dir/local$trace.o"
    done
done
outputs=(c2a_full.o c2a_trace.o)
for trace in 0 1; do
    "$tools/ld.lld" -m aicorelinux -Ttext=0 -static "$work/aic/local$trace.o" "$work/aiv/local$trace.o" \
        -o "$work/${outputs[$trace]}"
done
for image in "${outputs[@]}"; do mv "$work/$image" "$out/$image"; done
rm -r "$work"
