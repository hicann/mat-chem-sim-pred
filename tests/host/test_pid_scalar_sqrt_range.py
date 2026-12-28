# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile actual scalar helpers on Host, without creating any NPU API."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = [
    "process_capability_metrics",
    "control_performance_metrics",
    "residual_diagnostics",
    "windowed_residual_diagnostics",
]


def actual_helper(source):
    """Extract the complete real helper, omitting only its device annotation."""
    start = source.index("__aicore__ inline float SqrtNewton(float value)")
    opening = source.index("{", start)
    depth, cursor = 1, opening + 1
    while depth:
        depth += (source[cursor] == "{") - (source[cursor] == "}")
        cursor += 1
    return source[start:cursor].replace("__aicore__ ", "", 1)


DRIVER = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

int main()
{
    static_assert(sizeof(float) == sizeof(uint32_t), "binary32 Host required");
    uint32_t checked = 0U;
    uint32_t mismatches = 0U;
    float max_relative_error = 0.0f;
    auto check = [&](uint32_t bits) {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        const float expected = std::sqrt(value);
        const float actual = SqrtNewton(value);
        const float relative = std::abs(actual / expected - 1.0f);
        ++checked;
        if (!std::isfinite(actual) || relative > 5.0e-6f) {
            if (mismatches < 5U) {
                std::printf("bits=%08x actual=%.9g expected=%.9g\n", bits, actual, expected);
            }
            ++mismatches;
        }
        if (relative > max_relative_error) {
            max_relative_error = relative;
        }
    };
    // Every normal exponent, including the minimum normal and maximum finite.
    for (uint32_t exponent = 1U; exponent < 255U; ++exponent) {
        for (uint32_t fraction = 0U; fraction < 32U; ++fraction) {
            check((exponent << 23U) | (fraction << 18U));
        }
        check((exponent << 23U) | 1U);
        check((exponent << 23U) | 0x7ffffeU);
        check((exponent << 23U) | 0x7fffffU);
    }
    // Every subnormal leading-bit position and both ends of its range.
    for (uint32_t leading = 0U; leading < 23U; ++leading) {
        check(1U << leading);
        check((1U << (leading + 1U)) - 1U);
    }
    // Deterministic dense mantissas distributed over the entire finite range.
    uint32_t state = 0x12345678U;
    for (uint32_t index = 0U; index < 100000U; ++index) {
        state ^= state << 13U;
        state ^= state >> 17U;
        state ^= state << 5U;
        check(1U + state % 0x7f7fffffU);
    }
    // Retain the existing handling for zero, negative and nonfinite values.
    const float nonpositive[] = {0.0f, -0.0f, -1.0f,
        -std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::infinity()};
    for (float value : nonpositive) {
        const float actual = SqrtNewton(value);
        if (actual != 0.0f || std::signbit(actual)) {
            ++mismatches;
        }
    }
    if (!std::isnan(SqrtNewton(std::numeric_limits<float>::quiet_NaN())) ||
        !std::isnan(SqrtNewton(std::numeric_limits<float>::infinity()))) {
        ++mismatches;
    }
    std::printf("checked=%u mismatches=%u max_relative_error=%.9g\n",
                checked, mismatches, max_relative_error);
    return mismatches == 0U ? 0 : 1;
}
"""


@pytest.mark.parametrize("op", OPS)
def test_original_scalar_helper_full_exponent_range(op, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip(
            "A real Host C++ compiler is required; no NPU compiler is substituted."
        )
    kernel = ROOT / f"pid/pid_{op}/op_kernel/pid_{op}_kernel.cpp"
    include = re.search(r'#include "../../common/(pid_\w+_kernel.h)"', kernel.read_text())
    assert include
    common = ROOT / "pid/common"
    if include[1] != "pid_scalar_kernel.h":
        assert '#include "pid_scalar_kernel.h"' in (common / include[1]).read_text()
    helper = actual_helper((common / "pid_scalar_kernel.h").read_text())
    includes, main = DRIVER.split("int main()", 1)
    cpp = tmp_path / "actual_scalar_helper.cpp"
    cpp.write_text(includes + helper + "\nint main()" + main)
    binary = tmp_path / "actual_scalar_helper"
    built = subprocess.run(
        [compiler, "-std=c++17", "-O0", "-fno-fast-math", str(cpp), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert re.search(r"checked=108936 mismatches=0", run.stdout), run.stdout
