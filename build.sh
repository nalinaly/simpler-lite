#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
out=${1:-"$root/build"}
bash "$root/tools/build_kernel.sh" "$out" "${JOBS:-6}"
bash "$root/tools/build_launcher.sh" "$out"
tmp=$(mktemp -d "$out/model.XXXXXX")
trap 'rm -r "$tmp"' EXIT
gzip -dc "$root/model/c2a_128k.bin.gz" > "$tmp/model.bin"
mv "$tmp/model.bin" "$out/model.bin"
printf '构建完成 %s\n' "$out"
