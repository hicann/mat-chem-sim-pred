#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# Install each manifest package into its own directory, optionally running its ACLNN smoke test.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/lib/common.sh
source "$REPO_ROOT/scripts/lib/common.sh"

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    die "usage: $0 <package-dir> <new-install-dir> [logical-device]"
fi
package_dir="$(cd "$1" && pwd)"
install_dir="$2"
device="${3:-}"
if [ -n "$device" ] && [[ ! "$device" =~ ^[0-9]+$ ]]; then
    die "logical-device must be a nonnegative integer"
fi
source_cann_env
set -u

records="$(python3 - "$package_dir/manifest.json" "$device" <<'PYTHON'
import json
import re
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
device = sys.argv[2]
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
packages = manifest["packages"]
if not packages or manifest["count"] != len(packages):
    raise ValueError("OPP manifest has an invalid package count")
seen = set()
for entry in packages:
    op = entry["op"]
    package = entry["package"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", op):
        raise ValueError(f"Invalid operator path in OPP manifest: {op!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.run", package) or package in seen:
        raise ValueError(f"Invalid or duplicate OPP package: {package!r}")
    artifact = manifest_path.parent / package
    if not artifact.is_file() or artifact.is_symlink():
        raise ValueError(f"Missing or nonregular OPP package: {artifact}")
    seen.add(package)
    print(f"{op}\t{package}")
PYTHON
)"

mkdir -p "$(dirname "$install_dir")"
mkdir "$install_dir"
install_dir="$(cd "$install_dir" && pwd)"
report="$(mktemp "$package_dir/.verification.XXXXXX")"
trap 'rm -f -- "$report"' EXIT
printf 'operator\tpackage\tsha256\tinstall\tsmoke\n' > "$report"

run_smoke() (
    local op="$1" vendor="$2" target="$3" toolkit api arch smoke_src op_root
    toolkit="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}"
    op_root="$REPO_ROOT/$op"
    smoke_src="$op_root/examples/test_aclnn_${op##*/}.cpp"
    if [ -f "$op_root/opp/test_aclnn_${op##*/}.cpp" ]; then
        smoke_src="$op_root/opp/test_aclnn_${op##*/}.cpp"
    fi
    [ -n "$toolkit" ] && [ -d "$toolkit/include" ] || die "CANN headers not found"
    [ -f "$smoke_src" ] || die "$op has no ACLNN smoke source at $smoke_src"
    api="$vendor/op_api"
    arch="$(uname -m)"
    export ASCEND_CUSTOM_OPP_PATH="$vendor"
    export LD_LIBRARY_PATH="$api/lib:$vendor/op_impl/ai_core/tbe/op_tiling/lib/linux/$arch:$vendor/op_proto/lib/linux/$arch:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
    "${CXX:-g++}" -std=c++17 -O2 "$smoke_src" -I"$op_root" -I"$api/include" \
        -I"$toolkit/include" "$api/lib/libcust_opapi.so" -L"$toolkit/lib64" \
        -lnnopbase -lascendcl -ldl -Wl,-rpath,"$api/lib" -o "$target"
    ldd "$target" | grep -F "libcust_opapi.so => $api/lib/libcust_opapi.so ("
    MATCHEM_SMOKE_DEVICE="$device" "$target" "$device"
)

while IFS=$'\t' read -r op package; do
    target="$install_dir/${package%.run}"
    mkdir "$target"
    digest="$(sha256sum "$package_dir/$package")"
    bash "$package_dir/$package" --install-path="$target" --quiet
    shopt -s nullglob
    env_scripts=("$target"/vendors/*/bin/set_env.bash)
    shopt -u nullglob
    [ "${#env_scripts[@]}" -eq 1 ] || die "$package did not install exactly one vendor environment"
    vendor="${env_scripts[0]%/bin/set_env.bash}"
    [ -f "$vendor/op_api/lib/libcust_opapi.so" ] || die "$package is missing the installed ACLNN library"
    stems=("${op##*/}")
    if [ -d "$REPO_ROOT/$op/opp/op_kernel" ]; then
        stems=()
        for entry in "$REPO_ROOT/$op/opp/op_kernel/"*.cpp; do
            [ -f "$entry" ] || die "$op has no OPP kernel entry"
            stems+=("$(basename "$entry" .cpp)")
        done
    fi
    for stem in "${stems[@]}"; do
        [ -f "$vendor/op_api/include/aclnn_${stem}.h" ] || die "$package is missing aclnn_${stem}.h"
    done
    kernel_dir="$vendor/op_impl/ai_core/tbe/kernel"
    [ -d "$kernel_dir" ] || die "$package is missing the installed kernel directory"
    if [ -d "$REPO_ROOT/$op/opp/op_kernel" ]; then
        for stem in "${stems[@]}"; do
            [ -n "$(find "$kernel_dir" -type f -path "*/$stem/*.o" -size +0c -print -quit)" ] \
                || die "$package is missing the $stem device binary"
        done
        python3 - "$REPO_ROOT/$op" "$vendor/op_api/lib/libcust_opapi.so" <<'PYTHON'
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
prototype, = (root / 'msopgen').glob('*.json')
symbols = subprocess.check_output(['nm', '-D', '--defined-only', sys.argv[2]], text=True)
exports = {line.split()[-1].split('@')[0] for line in symbols.splitlines() if line.strip()}
for entry in json.loads(prototype.read_text(encoding='utf-8')):
    for suffix in ('', 'GetWorkspaceSize'):
        symbol = 'aclnn' + entry['op'] + suffix
        if symbol not in exports:
            raise SystemExit(f'Missing ACLNN export: {symbol}')
PYTHON
    fi
    [ -n "$(find "$kernel_dir" -type f -name '*.o' -print -quit)" ] || die "$package contains no device binary"
    smoke="not_requested"
    if [ -n "$device" ]; then
        run_smoke "$op" "$vendor" "$target/smoke" | tee "$package_dir/${package%.run}.smoke.log"
        smoke="passed"
    fi
    printf '%s\t%s\t%s\tpassed\t%s\n' "$op" "$package" "${digest%% *}" "$smoke" >> "$report"
done <<< "$records"

mv -- "$report" "$package_dir/verification.tsv"
cat "$package_dir/verification.tsv"
