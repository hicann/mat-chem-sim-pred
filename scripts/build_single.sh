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
# 单算子编译 / 清理。
# 每个算子仍是独立 CMake 工程（-S <op>），这是当前阶段的契约。

# PyPTO / Python 后端：命令由算子自己的 op.yaml 声明，build.sh 只负责调度。
build_single_pypto() {
    local op="$1" backend build_cmd test_cmd
    backend="$(op_backend "$op")"
    [ -f "$op/op.yaml" ] || { echo "[FAIL] $op — op.yaml not found"; return 1; }

    build_cmd="$(op_field "$op" build 2>/dev/null || true)"
    test_cmd="$(op_field "$op" test 2>/dev/null || true)"
    build_cmd="${build_cmd:-${PYTHON_BIN:-python3} -m pip install -e .}"
    test_cmd="${test_cmd:-${PYTHON_BIN:-python3} -m pytest tests -q}"

    echo "[BUILD] $op (backend=$backend)"
    ( cd "$op" && bash -c "$build_cmd" ) \
        || { echo "[FAIL] $op — backend build failed: $build_cmd"; return 1; }

    if [ "$BUILD_ONLY" != "true" ] && [ "$RUN_TEST" = true ] && [ "$UT_MODE" != "off" ]; then
        echo "[TEST] $op (backend=$backend)"
        ( cd "$op" && bash -c "$test_cmd" ) \
            || { echo "[FAIL] $op — backend test failed: $test_cmd"; return 1; }
    fi
    echo "[ OK ] $op"
    return 0
}

# Configure and build run in separate processes; use the SDK actually selected by CMake.
configured_cann_env() {
    local build_dir="$1" root llvm_objdump
    root="$(sed -n 's/^MATCHEM_CANN_ROOT:PATH=//p' "$build_dir/CMakeCache.txt")"
    llvm_objdump="$(sed -n 's/^MATCHEM_CANN_LLVM_OBJDUMP:FILEPATH=//p' "$build_dir/CMakeCache.txt")"
    if [ ! -d "$root" ]; then
        echo "[FAIL] Selected CANN root is unavailable" >&2
        return 1
    fi
    export ASCEND_CANN_PACKAGE_PATH="$root" ASCEND_TOOLKIT_HOME="$root" ASCEND_HOME_PATH="$root"
    if [ -f "$root/set_env.sh" ]; then
        # shellcheck disable=SC1090
        source "$root/set_env.sh" || return 1
    fi
    if [ ! -x "$llvm_objdump" ]; then
        echo "[FAIL] Selected CANN compiler has no executable llvm-objdump" >&2
        return 1
    fi
    export PATH="${llvm_objdump%/*}:$PATH"
    log_info "CANN build environment: $root"
}

build_single() (
    local op="$1" want_tests=false
    if [ "$(op_backend "$op")" != ascendc ]; then
        build_single_pypto "$op"
        return $?
    fi
    if [ ! -f "$op/CMakeLists.txt" ]; then
        echo "[SKIP] $op — CMakeLists.txt not found"
        return 1
    fi
    echo "[BUILD] $op (SOC=$SOC_VERSION, type=$BUILD_TYPE, jobs=$JOBS)"

    # UT 策略：--ut=off 不编 UT；required 缺 GTest 直接失败；auto 缺 GTest 跳过。
    if [ "$BUILD_ONLY" != "true" ] && [ "$RUN_TEST" = true ] && [ "$UT_MODE" != "off" ] && [ -d "$op/tests" ]; then
        if [ "$HAS_GTEST" = true ]; then
            want_tests=true
        elif [ "$UT_MODE" = required ]; then
            echo "[FAIL] $op — GTest is required (--ut=required) but not found"
            return 1
        fi
    fi

    # 从仓根配置、用 -DMATCHEM_OP 只聚合本算子：算子目录不再单独 cmake -S，
    # 这样算子 CMakeLists 可以保持声明式、不引用仓外路径（社区形态）。
    local build_dir="build/$op"
    local args=(-S "$REPO_ROOT" -B "$build_dir" -DMATCHEM_OP="$op"
        -DCMAKE_BUILD_TYPE="$BUILD_TYPE" -DSOC_VERSION="$SOC_VERSION")
    if [ "$want_tests" = true ]; then
        args+=(-DBUILD_TESTS=ON)
    else
        args+=(-DBUILD_TESTS=OFF)
    fi

    cmake "${args[@]}" \
        || { echo "[FAIL] $op — cmake configure failed"; return 1; }

    # 没有 CANN 时只完成配置：不编译、不跑 ctest，明确报 SKIP（不会假绿）
    local cann_ok=""
    if [ -f "$build_dir/CMakeCache.txt" ]; then
        cann_ok=$(grep -E '^MATCHEM_CANN_AVAILABLE:BOOL=' "$build_dir/CMakeCache.txt" | head -1 | cut -d= -f2)
    fi
    if [ "$cann_ok" != "TRUE" ]; then
        echo "[SKIP] $op — 未找到 CANN（ASCEND_CANN_PACKAGE_PATH/ASCEND_TOOLKIT_HOME），仅完成配置"
        return 0
    fi

    local requires_cann_env
    requires_cann_env="$(sed -n 's/^MATCHEM_REQUIRES_CANN_ENV:BOOL=//p' "$build_dir/CMakeCache.txt")"
    if [ "$requires_cann_env" != FALSE ]; then
        configured_cann_env "$build_dir" \
            || { echo "[FAIL] $op — selected CANN environment failed"; return 1; }
    fi

    cmake --build "$build_dir" -j "$JOBS" \
        || { echo "[FAIL] $op — compile failed"; return 1; }

    if [ "$want_tests" = true ]; then
        echo "[TEST] $op"
        # 用 cd 而非 ctest --test-dir：后者需要 CMake >= 3.20，本仓下限是 3.16。
        # 先检查用例数，避免测试注册失效时 ctest 以 "No tests were found" 假绿。
        local test_inventory
        test_inventory="$(cd "$build_dir" && ctest -N)" \
            || { echo "[FAIL] $op — ctest inventory failed"; return 1; }
        printf '%s\n' "$test_inventory" | grep -Eq 'Total Tests: [1-9][0-9]*' \
            || { echo "[FAIL] $op — no CTest tests registered"; return 1; }
        # Host libraries live in the nested operator tree; Ascend C puts kernels in lib/.
        ( cd "$build_dir" && \
            LD_LIBRARY_PATH="$PWD/$op:$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            ctest --output-on-failure -j "$JOBS" ) \
            || { echo "[FAIL] $op — ctest failed"; return 1; }
    fi
    echo "[ OK ] $op"
    return 0
)

clean_single() {
    local op="$1"
    if [ "$(op_backend "$op")" != ascendc ]; then
        echo "[CLEAN] $op (backend=$(op_backend "$op"))"
        rm -rf "$op/build" "$op/dist" "$op"/*.egg-info
        return 0
    fi
    # 新构建目录 build/<op>；$op/build 是旧版单算子工程的遗留路径，一并清理
    local build_dir="build/$op"
    if [ -d "$build_dir" ]; then
        echo "[CLEAN] $build_dir"
        rm -rf "$build_dir"
    fi
    if [ -d "$op/build" ]; then
        echo "[CLEAN] $op/build（旧路径）"
        rm -rf "$op/build"
    fi
}
