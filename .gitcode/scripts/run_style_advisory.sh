#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/scripts/check_style.py" ]; then
    REPO_ROOT="$SCRIPT_DIR"
else
    REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
cd "$REPO_ROOT"

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}"

if ! git diff --name-only --diff-filter=ACMR -z HEAD^1 HEAD > style_filelist.z; then
    echo "[style] Warning: failed to compute changed file list; skipping advisory style check."
    exit 0
fi

if ! python3 -m pre_commit --version >/dev/null 2>&1; then
    python3 -m pip install 'pre-commit>=4.0.0' || {
        echo "[style] Warning: pre-commit is unavailable; skipping advisory style check."
        exit 0
    }
fi

python3 scripts/check_style.py --filelist style_filelist.z --advisory || true
exit 0
