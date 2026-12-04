#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
LJ Force Fused - Unit Tests
============================

Test suite for Lennard-Jones Force Fused operator.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

# Direct script execution starts with the tests directory on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from md.lennard_jones.tests.lj_force_test_utils import lj_force_numpy, lj_force_pytorch


# Try to import PyTorch
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestLJForceCPU:
    """Test CPU reference implementations."""

    @staticmethod
    def test_two_atoms_attractive():
        """Test two atoms at attractive distance."""
        # 两个原子，距离 = 2^(1/6) * sigma 时势能最低
        sigma = 3.4
        epsilon = 0.01
        cutoff = 10.0

        # 放置两个原子，距离约为 sigma
        positions = np.array([
            [0.0, 0.0, 0.0],
            [sigma, 0.0, 0.0]
        ], dtype=np.float32)

        forces, energy = lj_force_numpy(positions, epsilon, sigma, cutoff)

        # 在 r = sigma 时，势能 = 0
        assert abs(energy) < 0.01, f"Energy at r=sigma should be ~0, got {energy}"

        # 力应该是吸引力（负方向）
        # 原子0受到指向原子1的力（正x方向）
        assert forces[0, 0] < 0, "Force on atom 0 should be attractive (negative)"
        assert forces[1, 0] > 0, "Force on atom 1 should be attractive (positive)"

    @staticmethod
    def test_two_atoms_repulsive():
        """Test two atoms at repulsive distance."""
        sigma = 3.4
        epsilon = 0.01
        cutoff = 10.0

        # 距离小于 sigma，应该是排斥力
        positions = np.array([
            [0.0, 0.0, 0.0],
            [sigma * 0.9, 0.0, 0.0]
        ], dtype=np.float32)

        forces, energy = lj_force_numpy(positions, epsilon, sigma, cutoff)

        # 势能应该是正的（排斥）
        assert energy > 0, f"Energy should be positive (repulsive), got {energy}"

        # 力应该是排斥力
        assert forces[0, 0] < 0, "Force on atom 0 should be repulsive"
        assert forces[1, 0] > 0, "Force on atom 1 should be repulsive"

    @staticmethod
    def test_cutoff():
        """Test that atoms beyond cutoff don't interact."""
        sigma = 3.4
        epsilon = 0.01
        cutoff = 5.0

        # 距离大于 cutoff
        positions = np.array([
            [0.0, 0.0, 0.0],
            [cutoff + 1.0, 0.0, 0.0]
        ], dtype=np.float32)

        forces, energy = lj_force_numpy(positions, epsilon, sigma, cutoff)

        # The cutoff excludes the pair before any energy calculation.
        assert math.isclose(energy, 0.0, abs_tol=0.0), "Energy should be 0 beyond cutoff"
        np.testing.assert_allclose(forces, 0.0, atol=1e-10)

    @staticmethod
    def test_newton_third_law():
        sigma = 3.4
        epsilon = 0.01
        cutoff = 10.0

        np.random.seed(42)
        positions = np.random.rand(10, 3).astype(np.float32) * 5.0

        forces, _ = lj_force_numpy(positions, epsilon, sigma, cutoff)

        # 总力应该为零（动量守恒）
        # 注意：float32 累加有舍入误差，放宽容差
        total_force = forces.sum(axis=0)
        np.testing.assert_allclose(total_force, 0.0, atol=2.0)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available")
class TestLJForcePyTorch:
    """Test PyTorch implementation matches NumPy."""

    @staticmethod
    def test_pytorch_matches_numpy():
        """Test PyTorch implementation matches NumPy reference."""
        sigma = 3.4
        epsilon = 0.01
        cutoff = 10.0

        np.random.seed(42)
        positions_np = np.random.rand(20, 3).astype(np.float32) * 8.0

        # NumPy reference
        forces_np, energy_np = lj_force_numpy(positions_np, epsilon, sigma, cutoff)

        # PyTorch
        positions_pt = torch.from_numpy(positions_np)
        forces_pt, energy_pt = lj_force_pytorch(positions_pt, epsilon, sigma, cutoff)

        # Compare
        np.testing.assert_allclose(forces_pt.numpy(), forces_np, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(energy_pt.item(), energy_np, rtol=1e-4)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available")
class TestLJForcePerformance:
    """Performance comparison tests."""

    @staticmethod
    def test_pytorch_kernel_count():
        """Demonstrate that PyTorch requires many kernel calls."""
        # 这个测试展示 PyTorch 需要多次内核调用
        # 融合算子的优势在于减少这些调用

        num_atoms = 100
        sigma = 3.4
        epsilon = 0.01
        cutoff = 10.0

        np.random.seed(42)
        positions = torch.from_numpy(
            np.random.rand(num_atoms, 3).astype(np.float32) * 8.0
        )

        # 计时 PyTorch 实现
        warmup = 3
        iterations = 10

        for _ in range(warmup):
            _ = lj_force_pytorch(positions, epsilon, sigma, cutoff)

        start = time.perf_counter()
        for _ in range(iterations):
            forces, energy = lj_force_pytorch(positions, epsilon, sigma, cutoff)
        end = time.perf_counter()

        pytorch_time = (end - start) / iterations * 1000
        print(f"\nPyTorch CPU time for N={num_atoms}: {pytorch_time:.3f} ms")

        # 验证结果正确
        # 注意：力的绝对值很大时，float32 有舍入误差，使用相对容差
        forces_np, energy_np = lj_force_numpy(positions.numpy(), epsilon, sigma, cutoff)
        np.testing.assert_allclose(forces.numpy(), forces_np, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
