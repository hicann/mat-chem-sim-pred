# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
LJ Force Fused Operator - Python Wrapper and Benchmark

对比:
1. PyTorch CPU 实现 (多次内核调用)
2. PyTorch NPU 实现 (多次内核调用)
3. 自定义融合算子 (单次内核调用)
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np

# Direct script execution starts with the tests directory on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from md.lennard_jones.tests.lj_force_test_utils import LJForceNPU, lj_force_numpy, lj_force_pytorch

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import torch_npu  # noqa: F401 - registers the torch.npu backend
    HAS_NPU = True
except ImportError:
    HAS_NPU = False


LOGGER = logging.getLogger("md.lennard_jones.benchmark")
_OUTPUT_HANDLER = logging.StreamHandler()


def _log(message, *args, level=logging.INFO):
    if not LOGGER.handlers:
        LOGGER.addHandler(_OUTPUT_HANDLER)
        LOGGER.setLevel(logging.INFO)
        LOGGER.propagate = False

    # A previous stdout redirection may have closed its stream.
    _OUTPUT_HANDLER.stream = sys.stdout
    LOGGER.log(level, message, *args)


def benchmark_numpy(positions, epsilon, sigma, cutoff, warmup=2, iterations=10):
    """NumPy 性能测试"""
    for _ in range(warmup):
        _ = lj_force_numpy(positions, epsilon, sigma, cutoff)

    start = time.perf_counter()
    for _ in range(iterations):
        _ = lj_force_numpy(positions, epsilon, sigma, cutoff)
    end = time.perf_counter()

    return (end - start) / iterations * 1000


def benchmark_pytorch_cpu(positions, epsilon, sigma, cutoff, warmup=5, iterations=20):
    """PyTorch CPU 性能测试"""
    if not HAS_TORCH:
        return None

    pos_tensor = torch.from_numpy(positions)

    for _ in range(warmup):
        _ = lj_force_pytorch(pos_tensor, epsilon, sigma, cutoff)

    start = time.perf_counter()
    for _ in range(iterations):
        _ = lj_force_pytorch(pos_tensor, epsilon, sigma, cutoff)
    end = time.perf_counter()

    return (end - start) / iterations * 1000


def benchmark_custom_npu(positions, epsilon, sigma, cutoff, op, warmup=5, iterations=20):
    """自定义算子性能测试"""
    for _ in range(warmup):
        _ = op(positions, epsilon, sigma, cutoff)

    start = time.perf_counter()
    for _ in range(iterations):
        _ = op(positions, epsilon, sigma, cutoff)
    end = time.perf_counter()

    return (end - start) / iterations * 1000


def verify_precision(positions, epsilon, sigma, cutoff, op):
    """验证精度"""
    forces_ref, energy_ref = lj_force_numpy(positions, epsilon, sigma, cutoff)
    forces_npu, energy_npu = op(positions, epsilon, sigma, cutoff)

    force_max_err = np.max(np.abs(forces_npu - forces_ref))
    force_mean_err = np.mean(np.abs(forces_npu - forces_ref))
    energy_err = abs(energy_npu - energy_ref)

    # 相对误差
    if abs(energy_ref) > 1e-6:
        energy_rel_err = energy_err / abs(energy_ref)
    else:
        energy_rel_err = 0.0

    return {
        'force_max_err': force_max_err,
        'force_mean_err': force_mean_err,
        'energy_err': energy_err,
        'energy_rel_err': energy_rel_err,
        'forces_ref': forces_ref,
        'forces_npu': forces_npu,
        'energy_ref': energy_ref,
        'energy_npu': energy_npu,
    }


def run_benchmark(num_atoms, epsilon, sigma, cutoff, op):
    """运行单个配置的性能测试"""
    _log("\n" + "=" * 70)
    _log("Configuration: N_atoms=%s, ε=%s, σ=%s, cutoff=%s", num_atoms, epsilon, sigma, cutoff)
    pairs = num_atoms * (num_atoms - 1) // 2
    _log("Atom pairs: %s", f"{pairs:,}")
    _log("=" * 70)

    # 生成随机原子坐标（在一个盒子内）
    np.random.seed(42)
    box_size = cutoff * 2
    positions = np.random.rand(num_atoms, 3).astype(np.float32) * box_size

    # 精度验证
    result = verify_precision(positions, epsilon, sigma, cutoff, op)
    _log("\nPrecision (vs NumPy):")
    _log("  Force max error:   %.2e", result["force_max_err"])
    _log("  Force mean error:  %.2e", result["force_mean_err"])
    _log("  Energy error:      %.2e", result["energy_err"])
    _log("  Energy rel error:  %.2e", result["energy_rel_err"])
    _log("  Energy ref:        %.6f", result["energy_ref"])
    _log("  Energy NPU:        %.6f", result["energy_npu"])

    # 性能测试
    _log("\nPerformance:")
    results = {}

    # NumPy (只对小规模测试)
    if num_atoms <= 200:
        time_numpy = benchmark_numpy(positions, epsilon, sigma, cutoff)
        results['NumPy'] = time_numpy
        _log("  NumPy CPU:         %.3f ms", time_numpy)
    else:
        _log("  NumPy CPU:         (skipped, too slow)")

    # PyTorch CPU
    time_torch = benchmark_pytorch_cpu(positions, epsilon, sigma, cutoff)
    if time_torch:
        results['PyTorch CPU'] = time_torch
        _log("  PyTorch CPU:       %.3f ms", time_torch)

    # Custom NPU
    time_custom = benchmark_custom_npu(positions, epsilon, sigma, cutoff, op)
    results['Custom NPU'] = time_custom
    _log("  Custom Ascend C:   %.3f ms", time_custom)

    # 加速比
    _log("\nSpeedup:")
    if 'PyTorch CPU' in results:
        _log("  Custom vs PyTorch CPU: %.2fx", results["PyTorch CPU"] / time_custom)
    if 'NumPy' in results:
        _log("  Custom vs NumPy:       %.2fx", results["NumPy"] / time_custom)

    return results


def main():
    _log("=" * 70)
    _log("LJ Force Fused Operator Benchmark")
    _log("=" * 70)
    _log("PyTorch available: %s", HAS_TORCH)
    _log("NPU available: %s", HAS_NPU)

    # LJ 参数 (Argon)
    epsilon = 0.0103  # eV
    sigma = 3.4       # Angstrom
    cutoff = 10.0     # Angstrom

    # 初始化算子
    _log("\nInitializing ACL...")
    try:
        op = LJForceNPU()
    except Exception as e:
        _log("[ERROR] Cannot initialize NPU operator: %s", e, level=logging.ERROR)
        return

    # 测试不同规模
    configs = [
        64,    # 小规模
        128,   # 中等规模
        256,   # 较大规模
        512,   # 大规模
    ]

    all_results = []
    for num_atoms in configs:
        try:
            results = run_benchmark(num_atoms, epsilon, sigma, cutoff, op)
            all_results.append((num_atoms, results))
        except Exception as e:
            _log("Error with N=%s: %s", num_atoms, e, level=logging.ERROR)
            import traceback
            traceback.print_exc()

    # 汇总
    _log("\n" + "=" * 70)
    _log("Summary")
    _log("=" * 70)
    _log("%-10s %-12s %-12s %-12s %-12s %-10s", "N_atoms", "Pairs", "NumPy", "PyTorch", "Custom", "Speedup")
    _log("-" * 70)

    for num_atoms, results in all_results:
        pairs = num_atoms * (num_atoms - 1) // 2
        numpy_t = f"{results.get('NumPy', 0):.2f}" if results.get('NumPy') else "N/A"
        torch_t = f"{results.get('PyTorch CPU', 0):.2f}" if results.get('PyTorch CPU') else "N/A"
        custom_t = f"{results.get('Custom NPU', 0):.2f}"

        if results.get('PyTorch CPU') and results.get('Custom NPU'):
            speedup = f"{results['PyTorch CPU'] / results['Custom NPU']:.2f}x"
        else:
            speedup = "N/A"

        _log("%-10s %-12s %-12s %-12s %-12s %-10s", num_atoms, pairs, numpy_t, torch_t, custom_t, speedup)


if __name__ == "__main__":
    main()
