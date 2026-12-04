#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 参考实现测试：遍历算子的 tests/ 目录运行 pytest。
# 默认 auto：测试按实际依赖运行，required 显式保留旧目录契约。

reference_required_for_op() {
    local op="$1"
    case "$REFERENCE_MODE" in
        required) return 0 ;;
        auto|off) return 1 ;;
    esac
}

run_reference_tests() {
    local filelist="$1" filter_prefix="$2" common_dirs_str="$3"
    local overall_rc=0 ran_test=false python_bin op
    local -a missing_ref=()

    local common_changed=false
    if common_dirs_changed "$filelist" "$common_dirs_str"; then
        common_changed=true
    fi

    if [ -n "${ASCEND_TOOLKIT_HOME:-}" ] && [ -f "${ASCEND_TOOLKIT_HOME}/set_env.sh" ]; then
        source "${ASCEND_TOOLKIT_HOME}/set_env.sh" 2>/dev/null || true
    fi

    python_bin="${PYTHON_BIN:-python3}"
    "$python_bin" -m pip install pytest numpy 2>/dev/null || true
    "$python_bin" - <<'PY'
import importlib.util
import subprocess
import sys

required = ["numpy", "pytest", "torch"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
PY

    for op in "${ALL_OPERATORS[@]}"; do
        matches_prefix "$op" "$filter_prefix" || continue
        [ -d "$op/tests" ] || continue
        if [ "$common_changed" = false ] && [ -n "$filelist" ] && [ -f "$filelist" ]; then
            grep -q "^${op}/" "$filelist" 2>/dev/null || continue
        fi
        # 只有 required 校验旧布局；auto 由 pytest 解析实际 import。
        if reference_required_for_op "$op"; then
            if [ ! -f "$op/reference/reference.py" ] && [ ! -f "$op/reference/__init__.py" ]; then
                echo "[REF-MISSING] $op — tests/ 存在但缺少 reference/reference.py"
                missing_ref+=("$op")
                overall_rc=1
                continue
            fi
        elif [ "$REFERENCE_MODE" = auto ]; then
            echo "[REF-AUTO] $op — 按测试实际依赖运行，不限定正确性基准路径"
        fi
        ran_test=true
        echo "=== Reference test: $op ==="
        if ! ( cd "$op" && "$python_bin" -X faulthandler -m pytest tests -v --tb=short ); then
            overall_rc=1
        fi
    done

    if [ ${#missing_ref[@]} -gt 0 ]; then
        echo "----------------------------------------------------------------"
        echo "[REF-MISSING] ${#missing_ref[@]} operator(s) missing reference/:"
        printf '  %s\n' "${missing_ref[@]}"
    fi

    if [ "$ran_test" = false ] && [ ${#missing_ref[@]} -eq 0 ]; then
        echo "No operator files changed; reference tests are skipped."
    fi
    return $overall_rc
}
