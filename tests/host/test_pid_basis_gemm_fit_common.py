# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host verification tests for pid_basis_gemm::AlignUp and ComputeCoreNum."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include <limits>
#include "pid/common/pid_basis_gemm_fit_common.h"

int main() {
    if (pid_basis_gemm::AlignUp(16U, 0U) != 16U) return 1;
    if (pid_basis_gemm::AlignUp(0U, 32U) != 0U) return 2;
    if (pid_basis_gemm::AlignUp(1U, 32U) != 32U) return 3;
    if (pid_basis_gemm::AlignUp(32U, 32U) != 32U) return 4;
    if (pid_basis_gemm::AlignUp(UINT64_MAX - 1U, 32U) != UINT64_MAX - 1U) return 5;
    if (pid_basis_gemm::ComputeCoreNum(-1) != 1U) return 6;
    if (pid_basis_gemm::ComputeCoreNum(0) != 1U) return 7;
    if (pid_basis_gemm::ComputeCoreNum(16) != 1U) return 8;
    if (pid_basis_gemm::ComputeCoreNum(17) != 2U) return 9;
    if (pid_basis_gemm::ComputeCoreNum(4294967281LL) != 24U) return 10;
    if (pid_basis_gemm::ComputeCoreNum(4294967295LL) != 24U) return 11;
    if (pid_basis_gemm::ComputeCoreNum(4294967296LL) != 24U) return 12;
    if (pid_basis_gemm::ComputeCoreNum(std::numeric_limits<int64_t>::max()) != 24U) return 13;
    uint64_t aligned = 17;
    if (pid_basis_gemm::TryAlignUp(16, 0, aligned) || aligned != 17) return 14;
    if (pid_basis_gemm::TryAlignUp(UINT64_MAX, 2, aligned) || aligned != 17) return 15;
    if (!pid_basis_gemm::TryAlignUp(32, 3, aligned) || aligned != 33) return 16;
    if (!pid_basis_gemm::TryAlignUp(UINT64_MAX, 3, aligned) || aligned != UINT64_MAX) return 17;
    if (pid_basis_gemm::GetWorkspaceSize() != 32U) return 18;
    std::printf("PID_BASIS_COMMON_PASS\n");
    return 0;
}
"""


def test_pid_basis_gemm_fit_common_bounds(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A Host C++ compiler is required.")
    driver_cpp = tmp_path / "test_pid_basis_common.cpp"
    driver_cpp.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "test_pid_basis_common"
    cmd = [
        compiler, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror",
        "-I", str(ROOT), str(driver_cpp), "-o", str(binary),
    ]
    built = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "PID_BASIS_COMMON_PASS" in res.stdout
