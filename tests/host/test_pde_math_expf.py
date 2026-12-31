# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host verification tests for pde_math::pde_expf scaling accuracy and edge cases."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SHIM_HEADER = """#ifndef KERNEL_OPERATOR_H_SHIM
#define KERNEL_OPERATOR_H_SHIM
#include <cmath>
#include <cstdint>
#define __aicore__
namespace AscendC {
enum class RoundMode { CAST_FLOOR };
template <typename Src, typename Dst, RoundMode M>
inline Dst ScalarCast(Src x) { return static_cast<Dst>(std::floor(x)); }
}
#endif
"""

DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <limits>
#include "pde/pde_common/pde_math.h"

int main() {
    const float samples[] = {
        -88.0f, -10.0f, -2.0f, -1.0f, -0.3f, -0.1f, 0.0f, 0.1f, 0.5f, 1.0f, 2.0f, 10.0f, 88.0f
    };
    for (float x : samples) {
        const float actual = pde_math::pde_expf(x);
        const float expected = std::exp(x);
        const float rel = std::fabs(actual - expected) / expected;
        if (!std::isfinite(actual) || rel > 1e-4f) {
            std::printf("MISMATCH x=%.4f actual=%.9g expected=%.9g rel=%.6g\n", x, actual, expected, rel);
            return 1;
        }
    }
    if (pde_math::pde_expf(-89.0f) != 0.0f) {
        return 2;
    }
    if (!std::isnan(pde_math::pde_expf(std::numeric_limits<float>::quiet_NaN()))) {
        return 3;
    }
    if (std::fabs(pde_math::pde_sigmoidf(0.5f) - (1.0f / (1.0f + std::exp(-0.5f)))) > 1e-4f) {
        return 4;
    }
    if (std::fabs(pde_math::pde_tanhf(0.25f) - std::tanh(0.25f)) > 1e-4f) {
        return 5;
    }
    if (pde_math::pde_scale_pow2f(1.0f, INT32_MIN) != 0.0f) return 6;
    if (pde_math::pde_tanhf(1e-8f) != 1e-8f || pde_math::pde_tanhf(-1e-8f) != -1e-8f) return 7;
    for (int i = -8800; i <= 8800; ++i) {
        const float x = i / 100.0f;
        const float expected = std::exp(x);
        const float actual = pde_math::pde_expf(x);
        if (!std::isfinite(actual) || std::fabs(actual - expected) > 1e-5f * expected) return 8;
    }
    std::printf("PDE_EXPF_PASS\n");
    return 0;
}
"""


def test_pde_expf_accuracy_and_bounds(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A Host C++ compiler is required.")
    (tmp_path / "kernel_operator.h").write_text(SHIM_HEADER, encoding="utf-8")
    driver_cpp = tmp_path / "test_pde_expf.cpp"
    driver_cpp.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "test_pde_expf"
    cmd = [
        compiler, "-std=c++17", "-O0", "-fno-fast-math",
        "-I", str(tmp_path), "-I", str(ROOT), str(driver_cpp), "-o", str(binary),
    ]
    built = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "PDE_EXPF_PASS" in res.stdout
