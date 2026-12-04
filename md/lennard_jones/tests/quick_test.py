#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
LJForceFused 快速测试脚本 (含 NPU)
"""
import sys
import time
from pathlib import Path

import numpy as np

# Direct script execution starts with the tests directory on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from md.lennard_jones.tests.lj_force_test_utils import LJForceNPU


# ============================================================================
# CPU 参考实现
# ============================================================================


def lj_force_numpy(positions, epsilon, sigma, cutoff):
    """NumPy 参考实现"""
    num_atoms = positions.shape[0]
    forces = np.zeros_like(positions, dtype=np.float64)
    energy = 0.0

    cutoff_sq = cutoff * cutoff
    sigma2 = sigma * sigma
    sigma6 = sigma2 * sigma2 * sigma2
    _sigma12 = sigma6 * sigma6

    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            dz = positions[i, 2] - positions[j, 2]
            r_sq = dx * dx + dy * dy + dz * dz

            if r_sq < cutoff_sq and r_sq > 1e-10:
                r2_inv = 1.0 / r_sq
                r6_inv = r2_inv * r2_inv * r2_inv
                sigma6_r6 = sigma6 * r6_inv
                sigma12_r12 = sigma6_r6 * sigma6_r6

                potential = 4.0 * epsilon * (sigma12_r12 - sigma6_r6)
                energy += potential

                force_scalar = 24.0 * epsilon * r2_inv * (2.0 * sigma12_r12 - sigma6_r6)

                fx = force_scalar * dx
                fy = force_scalar * dy
                fz = force_scalar * dz

                forces[i, 0] += fx
                forces[i, 1] += fy
                forces[i, 2] += fz
                forces[j, 0] -= fx
                forces[j, 1] -= fy
                forces[j, 2] -= fz

    return forces.astype(np.float32), energy


def lj_force_pytorch(positions, epsilon, sigma, cutoff):
    """PyTorch 向量化实现"""
    import torch
    num_atoms = positions.shape[0]
    device = positions.device

    r_vec = positions.unsqueeze(1) - positions.unsqueeze(0)
    r_sq = (r_vec ** 2).sum(dim=-1)

    cutoff_sq = cutoff * cutoff
    valid = (r_sq < cutoff_sq) & (r_sq > 1e-10)
    upper_tri = torch.triu(torch.ones(num_atoms, num_atoms, dtype=torch.bool, device=device), diagonal=1)
    mask = valid & upper_tri

    r_sq_safe = torch.where(mask, r_sq, torch.ones_like(r_sq))
    r2_inv = 1.0 / r_sq_safe
    r6_inv = r2_inv ** 3

    sigma6 = sigma ** 6
    _sigma12 = sigma ** 12
    sigma6_r6 = sigma6 * r6_inv
    sigma12_r12 = sigma6_r6 ** 2

    potential = 4.0 * epsilon * (sigma12_r12 - sigma6_r6)
    potential = torch.where(mask, potential, torch.zeros_like(potential))
    energy = potential.sum()

    force_scalar = 24.0 * epsilon * r2_inv * (2.0 * sigma12_r12 - sigma6_r6)
    force_scalar = torch.where(mask, force_scalar, torch.zeros_like(force_scalar))
    f_vec = force_scalar.unsqueeze(-1) * r_vec
    forces = f_vec.sum(dim=1) - f_vec.sum(dim=0)

    return forces, energy


def test_cpu():
    """测试 CPU 参考实现"""
    print("=" * 60)
    print("CPU 参考实现测试")
    print("=" * 60)

    sigma, epsilon, cutoff = 3.4, 0.01, 10.0

    print("\n--- 两原子测试 ---")
    positions = np.array([[0, 0, 0], [sigma, 0, 0]], dtype=np.float32)
    forces, energy = lj_force_numpy(positions, epsilon, sigma, cutoff)
    total = forces.sum(axis=0)
    status = "PASS" if np.allclose(total, 0, atol=1e-6) else "FAIL"
    print(f"  能量: {energy:.6f}, 总力: {total}, 牛顿第三: [{status}]")

    print("\n--- 20原子测试 ---")
    np.random.seed(42)
    positions = np.random.rand(20, 3).astype(np.float32) * 15.0
    forces, energy = lj_force_numpy(positions, epsilon, sigma, cutoff)
    total = forces.sum(axis=0)
    status = "PASS" if np.allclose(total, 0, atol=1e-4) else "FAIL"
    print(f"  能量: {energy:.6f}, 总力: {total}, 牛顿第三: [{status}]")


def test_npu():
    """测试 NPU 融合算子"""
    print("\n" + "=" * 60)
    print("NPU 融合算子测试")
    print("=" * 60)

    try:
        op = LJForceNPU()
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    sigma, epsilon, cutoff = 3.4, 0.01, 10.0

    test_cases = [(20, "小"), (50, "中"), (100, "大")]

    for num_atoms, desc in test_cases:
        print(f"\n--- {desc}规模: {num_atoms} 原子 ---")
        np.random.seed(42)
        box = max(15.0, num_atoms ** (1 / 3) * 4.0)
        positions = np.random.rand(num_atoms, 3).astype(np.float32) * box

        # CPU 参考
        forces_cpu, energy_cpu = lj_force_numpy(positions, epsilon, sigma, cutoff)

        # NPU
        forces_npu, energy_npu = op(positions, epsilon, sigma, cutoff)

        # 比较
        force_err = np.abs(forces_npu - forces_cpu).max()
        energy_err = abs(energy_npu - energy_cpu)
        force_rel = force_err / (np.abs(forces_cpu).max() + 1e-10)
        energy_rel = energy_err / (abs(energy_cpu) + 1e-10)

        status = "PASS" if force_rel < 0.01 and energy_rel < 0.01 else "FAIL"
        print(f"  力误差: {force_err:.2e} (相对: {force_rel:.2e})")
        print(f"  能量: CPU={energy_cpu:.4f}, NPU={energy_npu:.4f}, 误差={energy_rel:.2e}")
        print(f"  状态: [{status}]")


def benchmark():
    """性能对比"""
    print("\n" + "=" * 60)
    print("性能对比 (NumPy vs PyTorch vs NPU)")
    print("=" * 60)

    try:
        import torch
        op = LJForceNPU()
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    sigma, epsilon, cutoff = 3.4, 0.01, 10.0
    test_cases = [64, 128, 256]

    print(f"\n{'N':<8} {'Pairs':<10} {'NumPy':<12} {'PyTorch':<12} {'NPU':<12} {'加速比':<10}")
    print("-" * 64)

    for num_atoms in test_cases:
        np.random.seed(42)
        box = max(15.0, num_atoms ** (1 / 3) * 4.0)
        pos_np = np.random.rand(num_atoms, 3).astype(np.float32) * box
        pos_pt = torch.from_numpy(pos_np)
        pairs = num_atoms * (num_atoms - 1) // 2

        # NumPy
        start = time.perf_counter()
        for _ in range(3):
            lj_force_numpy(pos_np, epsilon, sigma, cutoff)
        numpy_ms = (time.perf_counter() - start) / 3 * 1000

        # PyTorch
        for _ in range(3):
            lj_force_pytorch(pos_pt, epsilon, sigma, cutoff)
        start = time.perf_counter()
        for _ in range(10):
            lj_force_pytorch(pos_pt, epsilon, sigma, cutoff)
        pytorch_ms = (time.perf_counter() - start) / 10 * 1000

        # NPU
        for _ in range(3):
            op(pos_np, epsilon, sigma, cutoff)
        start = time.perf_counter()
        for _ in range(10):
            op(pos_np, epsilon, sigma, cutoff)
        npu_ms = (time.perf_counter() - start) / 10 * 1000

        speedup = pytorch_ms / npu_ms if npu_ms > 0 else 0
        print(f"{num_atoms:<8} {pairs:<10} {numpy_ms:<12.2f} {pytorch_ms:<12.2f} {npu_ms:<12.2f} {speedup:<10.2f}x")


if __name__ == "__main__":
    test_cpu()
    test_npu()
    benchmark()
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
