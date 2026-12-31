# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host verification tests for dpd_tiling.h standalone compile, division, overflow, and PBC guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER = r"""
#include "md/dissipative_particle_dynamics/op_kernel/dpd_tiling.h"
#include <cstdio>

int main() {
    const DpdTiling empty = calculate_tiling(0, 32, 16);
    if (empty.block_size != 0 || empty.num_blocks != 0 || empty.neighbor_capacity != 0 || empty.checksum != 0) {
        return 1;
    }
    const DpdTiling zero_cores = calculate_tiling(100, 0, 16);
    if (zero_cores.block_size != 0 || zero_cores.num_blocks != 0) {
        return 2;
    }
    const DpdTiling max_p = calculate_tiling(std::numeric_limits<int32_t>::max(), 32, 16);
    if (max_p.block_size != 67108864 || max_p.num_blocks != 32 ||
        max_p.neighbor_capacity != 2013265920) {
        return 3;
    }
    const DpdTiling huge = calculate_tiling(std::numeric_limits<int32_t>::max(), 1, 16);
    if (huge.neighbor_capacity != std::numeric_limits<int32_t>::max()) {
        return 4;
    }
    float x = 12.5f;
    float y = -2.0f;
    float z = 3.0f;
    const float bad_box[3] = {0.0f, 10.0f, -5.0f};
    apply_periodic_boundary(x, y, z, bad_box);
    if (x != 12.5f || std::fabs(y - 8.0f) > 1e-5f || z != 3.0f) {
        return 5;
    }
    apply_periodic_boundary(x, y, z, nullptr);
    const float d2 = pbc_distance_squared(0.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f, bad_box);
    if (std::fabs(d2 - 81.0f) > 1e-4f) {
        return 6;
    }
    if (calculate_tiling(12, 1, 0).num_blocks != 0) return 7;
    if (calculate_tiling(12, 1, -1).num_blocks != 0) return 8;
    std::printf("DPD_TILING_PASS\n");
    return 0;
}
"""


def test_dpd_tiling_standalone_and_guards(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A Host C++ compiler is required.")
    driver_cpp = tmp_path / "test_dpd_tiling.cpp"
    driver_cpp.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "test_dpd_tiling"
    cmd = [
        compiler, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror",
        "-I", str(ROOT), str(driver_cpp), "-o", str(binary),
    ]
    built = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "DPD_TILING_PASS" in res.stdout
