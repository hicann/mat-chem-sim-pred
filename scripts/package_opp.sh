#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 把算子打成 CANN custom opp 包：
#   msopgen gen -> 覆盖 op_host/op_kernel -> 生成工程 build.sh -> 收集 custom_opp_*.run
#
# 依赖：CANN toolkit（msopgen + 生成工程的 build.sh）。本脚本只做编排，不复制 CANN 工具。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

SOC=""
FRAMEWORK="tf"
OUT_DIR="build_out/opp"
REQUIRE_ALL=false
KEEP_WORK=false
OPS=()

die() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[package] $*"; }

prepare_aclnn_package() {
    local project="$1" json="$2" scaffold="$3"
    # The aclnn template builds install trees but has no .run target. Generate
    # the matching CANN tf scaffold only for its packaging scripts and CPack
    # block; the aclnn sources and manifest remain the actual deliverable.
    "$MSOPGEN_BIN" gen -i "$json" ${gen_args[@]+"${gen_args[@]}"} -f tf -c "$SOC_ARG" -lan cpp -out "$scaffold"
    [ -f "$scaffold/CMakeLists.txt" ] || die "failed to generate CANN packaging scaffold for $project"
    mkdir -p "$project/scripts" "$project/cmake/util/makeself"
    cp -rf "$scaffold/scripts/." "$project/scripts/"
    cp "$scaffold/cmake/makeself.cmake" "$project/cmake/makeself.cmake"
    cp "$scaffold/cmake/util/gen_version_info.sh" "$project/cmake/util/gen_version_info.sh"
    cp -rf "$scaffold/cmake/util/makeself/." "$project/cmake/util/makeself/"
    if ! grep -q 'CPACK_EXTERNAL_PACKAGE_SCRIPT' "$project/CMakeLists.txt"; then
        sed -n '/^# modify vendor_name in install.sh and upgrade.sh/,$p' "$scaffold/CMakeLists.txt" \
            >> "$project/CMakeLists.txt"
    fi
    if ! grep -q 'CPACK_EXTERNAL_PACKAGE_SCRIPT' "$project/CMakeLists.txt"; then
        die "CANN packaging scaffold has no CPack block for $project"
    fi
    printf '\nif(NOT DEFINED vendor_name)\n    set(vendor_name customize CACHE STRING "")\nendif()\n' \
        >> "$project/cmake/config.cmake"
    rm -rf "$scaffold"
}

usage() {
    cat <<'EOF'
Package selected operators as CANN custom opp packages.

Usage:
  bash scripts/package_opp.sh --soc=<SOC> [options] <op>...

Options:
  --soc=<SOC>            Target SOC version, e.g. Ascend910B1
  --framework=<name>     msopgen framework argument (default: tf)
  --out=<dir>            Output directory (default: build_out/opp)
  --require-all          Fail if any selected operator has no msopgen/*.json
  --keep-work            Keep the generated msopgen work directory
  -h, --help             Show this help

Each operator needs:
  <op>/msopgen/*.json    Operator prototype definition
  <op>/op_host/          Host implementation
  <op>/op_kernel/        Kernel implementation

Output:
  <out>/<op>_custom_opp_<os>_<arch>.run
  <out>/manifest.json
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --soc=*)        SOC="${1#--soc=}" ;;
        --soc)          shift; SOC="${1:-}" ;;
        --framework=*)  FRAMEWORK="${1#--framework=}" ;;
        --framework)    shift; FRAMEWORK="${1:-}" ;;
        --out=*)        OUT_DIR="${1#--out=}" ;;
        --out)          shift; OUT_DIR="${1:-}" ;;
        --require-all)  REQUIRE_ALL=true ;;
        --keep-work)    KEEP_WORK=true ;;
        -h|--help)      usage; exit 0 ;;
        -*)             die "unknown option: $1" ;;
        *)              OPS+=("$1") ;;
    esac
    shift
done

[ -n "$SOC" ] || die "--soc is required"
[ ${#OPS[@]} -gt 0 ] || die "at least one operator path is required"

MSOPGEN_BIN="${MSOPGEN_BIN:-}"
if [ -z "$MSOPGEN_BIN" ]; then
    MSOPGEN_BIN="$(command -v msopgen || command -v msOpGen || true)"
fi
[ -n "$MSOPGEN_BIN" ] && [ -x "$MSOPGEN_BIN" ] \
    || die "msopgen not found; source CANN set_env.sh or set MSOPGEN_BIN"

mkdir -p "$OUT_DIR"
WORK_DIR="$OUT_DIR/.work"
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR"

SOC_LOWER="$(printf '%s' "$SOC" | tr '[:upper:]' '[:lower:]')"
SOC_ARG="ai_core-${SOC_LOWER}"
RECORDS="$(mktemp)"
trap 'rm -f "$RECORDS"' EXIT

packed=0
skipped=0
for op in "${OPS[@]}"; do
    op="${op%/}"
    [ -d "$op" ] || die "operator directory not found: $op"
    name="$(basename "$op")"

    json="$(find "$op/msopgen" -maxdepth 1 -name '*.json' -print 2>/dev/null | head -1 || true)"
    if [ -z "$json" ]; then
        echo "[package][SKIP] $op — no msopgen/*.json"
        skipped=$((skipped + 1))
        continue
    fi
    [ -d "$op/op_host" ] || die "$op — missing op_host/"
    [ -d "$op/op_kernel" ] || die "$op — missing op_kernel/"

    project="$WORK_DIR/$name"
    log "msopgen gen $op -> $project"
    rm -rf "$project"
    # For a multi-entry package generate one scaffold non-interactively. The
    # explicit opp/ sources below register and build all entry points.
    gen_args=()
    if [ -d "$op/opp/op_host" ]; then
        primary=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))[0]["op"])' "$json")
        gen_args=(-op "$primary")
    fi
    "$MSOPGEN_BIN" gen -i "$json" ${gen_args[@]+"${gen_args[@]}"} -f "$FRAMEWORK" -c "$SOC_ARG" -lan cpp -out "$project"

    # Direct-launch operators can supply separate ACLNN registration and entry points.
    if [ -d "$op/opp/op_host" ]; then
        [ -d "$op/opp/op_kernel" ] || die "$op — missing opp/op_kernel"
        for part in op_host op_kernel; do
            for src in "$project/$part"/*.cpp "$project/$part"/*_tiling.h; do
                [ ! -f "$src" ] || rm -f -- "$src"
            done
            for src in "$op/$part"/*.h "$op/$part"/*.inc "$op/$part"/*_def.cpp "$op/$part"/*_kernel.cpp; do
                [ -f "$src" ] || continue
                file=${src##*/}
                if [[ "$file" == *.cpp ]]; then
                    file="${file%.cpp}.h"
                fi
                cp "$src" "$project/$part/$file"
            done
            cp -r "$op/opp/$part/." "$project/$part/"
        done
        for src in "$op"/*.h; do
            [ ! -f "$src" ] || cp "$src" "$project/"
        done
    else
        cp -rf "$op/op_host/." "$project/op_host/"
        cp -rf "$op/op_kernel/." "$project/op_kernel/"
    fi

    # Split Host sources already register the operator. Keep only that registration.
    if [ ! -d "$op/opp/op_host" ] && [ -f "$op/op_host/${name}_def.cpp" ] && [ ! -f "$op/op_host/${name}.cpp" ]; then
        rm -f -- "$project/op_host/${name}.cpp"
    fi
    # msopgen associates the generated kernel filename with the operator metadata.
    if [ ! -d "$op/opp/op_host" ] && [ -f "$op/op_kernel/${name}_kernel.cpp" ] && [ -f "$project/op_kernel/${name}.cpp" ] \
        && [ ! -f "$op/op_kernel/${name}.cpp" ]; then
        mv -f -- "$project/op_kernel/${name}_kernel.cpp" "$project/op_kernel/${name}.cpp"
    fi

    # 族共享头：op_host 里的 "../../common/..." 依赖族 common/。
    family="$(dirname "$op")"
    for src in "$family"/*.h; do
        [ ! -f "$src" ] || cp "$src" "$WORK_DIR/"
    done
    if [ -d "$family/common" ]; then
        mkdir -p "$WORK_DIR/common"
        cp -rf "$family/common/." "$WORK_DIR/common/"
    fi

    if [ "$FRAMEWORK" = "aclnn" ]; then
        prepare_aclnn_package "$project" "$json" "$WORK_DIR/${name}_tf_packaging"
    fi

    log "build $name (SOC=$SOC)"
    if [ "$FRAMEWORK" = "aclnn" ]; then
        ( cd "$project" && cmake -S . -B build_out )
        cmake --build "$project/build_out" --target op_kernel_pack
        cmake --build "$project/build_out" --target install
        cmake --build "$project/build_out" --target package
    else
        ( cd "$project" && bash build.sh )
    fi

    run_file="$(find "$project/build_out" -maxdepth 2 -name '*.run' -print 2>/dev/null | head -1 || true)"
    [ -n "$run_file" ] || die "$op — build finished but no custom_opp_*.run under build_out/"
    dest="$OUT_DIR/${name}_$(basename "$run_file")"
    cp "$run_file" "$dest"
    printf '%s\t%s\n' "$op" "$(basename "$dest")" >> "$RECORDS"
    packed=$((packed + 1))
    log "packed $dest"
done

if [ "$REQUIRE_ALL" = true ] && [ "$skipped" -gt 0 ]; then
    die "$skipped operator(s) have no msopgen/*.json; --require-all forbids skipping"
fi

python3 - "$OUT_DIR/manifest.json" "$SOC" "$FRAMEWORK" "$RECORDS" <<'PY'
import json
import sys
from pathlib import Path

out, soc, framework, records = sys.argv[1:5]
items = []
for line in Path(records).read_text().splitlines():
    if not line.strip():
        continue
    op, package = line.split("\t", 1)
    items.append({"op": op, "package": package})
manifest = {
    "soc": soc,
    "framework": framework,
    "count": len(items),
    "packages": items,
}
Path(out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(f"[package] manifest: {out} ({len(items)} package(s))")
PY

if [ "$KEEP_WORK" != true ]; then
    rm -rf "$WORK_DIR"
fi

log "done: packed=$packed skipped=$skipped out=$OUT_DIR"
