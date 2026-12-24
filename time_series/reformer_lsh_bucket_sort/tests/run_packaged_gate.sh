#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -eo pipefail
unset CDPATH

OP_ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPO_ROOT=$(cd "$OP_ROOT/../.." && pwd)
WORK_ROOT=${1:?usage: run_packaged_gate.sh <new-work-dir> [physical-device]}
DEVICE=${2-0}
if [ "$#" -gt 2 ] || [[ ! "$DEVICE" =~ ^[0-9]+$ ]]; then
    echo "Expected a nonnegative physical device ID" >&2
    exit 2
fi
if [ -e "$WORK_ROOT" ]; then
    echo "work directory already exists: $WORK_ROOT" >&2
    exit 17
fi
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
fi
set -u

mkdir -p -- "$(dirname -- "$WORK_ROOT")"
(umask 077 && mkdir -- "$WORK_ROOT")
WORK_ROOT=$(cd -- "$WORK_ROOT" && pwd)
# Resolve the caller's work directory before using repository-relative operator paths.
cd -- "$REPO_ROOT"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
    -s "$OP_ROOT/tests" -p 'test_*.py' -v
bash "$REPO_ROOT/scripts/package_opp.sh" --soc=Ascend910B --framework=aclnn \
    --require-all --out="$WORK_ROOT/packages" time_series/reformer_lsh_bucket_sort

# Preserve the standalone gate's physical-device interface. Only logical 0 is visible.
ASCEND_RT_VISIBLE_DEVICES="$DEVICE" bash "$REPO_ROOT/scripts/verify_opp_package.sh" \
    "$WORK_ROOT/packages" "$WORK_ROOT/installed" 0
