# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared Python references and ACL wrapper for Lennard-Jones tests."""

import ctypes
import os

import numpy as np


class LJForceNPU:
    """LJ Force NPU 算子封装"""

    def __init__(self):
        self.lib = None
        self.acl_initialized = False
        self.context = None
        self.stream = None

    def __del__(self):
        if self.acl_initialized:
            try:
                import acl
                if self.stream:
                    acl.rt.destroy_stream(self.stream)
                if self.context:
                    acl.rt.destroy_context(self.context)
                acl.rt.reset_device(0)
                acl.finalize()
            except (ImportError, OSError, RuntimeError):
                pass

    def __call__(self, positions, epsilon, sigma, cutoff):
        if not self.acl_initialized:
            self.init_acl()

        import acl

        num_atoms = positions.shape[0]
        positions_flat = np.ascontiguousarray(positions.flatten(), dtype=np.float32)

        # 力输出：连续布局（原子数 × 3）
        force_size = num_atoms * 3 * 4
        forces_out = np.zeros(num_atoms * 3, dtype=np.float32)

        max_cores = 32
        energy_buf = np.zeros(8 * max_cores, dtype=np.float32)

        pos_size = positions_flat.nbytes
        energy_size = energy_buf.nbytes
        workspace_size = 256

        pos_dev, _ = acl.rt.malloc(pos_size, 0)
        force_dev, _ = acl.rt.malloc(force_size, 0)
        energy_dev, _ = acl.rt.malloc(energy_size, 0)
        workspace_dev, _ = acl.rt.malloc(workspace_size, 0)

        acl.rt.memcpy(pos_dev, pos_size, positions_flat.ctypes.data, pos_size, 1)

        self.lib.aclnnLJForceDirect(
            ctypes.c_void_p(pos_dev),
            ctypes.c_void_p(force_dev),
            ctypes.c_void_p(energy_dev),
            ctypes.c_int32(num_atoms),
            ctypes.c_float(epsilon),
            ctypes.c_float(sigma),
            ctypes.c_float(cutoff),
            ctypes.c_void_p(workspace_dev),
            ctypes.c_uint64(workspace_size),
            ctypes.c_void_p(self.stream)
        )

        acl.rt.synchronize_stream(self.stream)

        acl.rt.memcpy(forces_out.ctypes.data, force_size, force_dev, force_size, 2)
        acl.rt.memcpy(energy_buf.ctypes.data, energy_size, energy_dev, energy_size, 2)

        acl.rt.free(pos_dev)
        acl.rt.free(force_dev)
        acl.rt.free(energy_dev)
        acl.rt.free(workspace_dev)

        forces = forces_out.reshape(num_atoms, 3).copy()

        energy = energy_buf.sum()

        return forces, energy

    def init_acl(self, device_id=0):
        try:
            import acl

            ret = acl.init()
            if ret != 0:
                pass

            ret = acl.rt.set_device(device_id)
            self.context, ret = acl.rt.create_context(device_id)
            self.stream, ret = acl.rt.create_stream()

            self.acl_initialized = True
            self._load_library()

        except ImportError as exc:
            raise RuntimeError("acl module not available") from exc

    def _load_library(self):
        ascend_home = os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')
        acl_lib_path = os.path.join(ascend_home, 'lib64', 'libascendcl.so')
        if os.path.exists(acl_lib_path):
            ctypes.CDLL(acl_lib_path, mode=ctypes.RTLD_GLOBAL)

        lib_paths = [
            "./build/lib/liblj_force.so",
            "../build/lib/liblj_force.so",
        ]
        for path in lib_paths:
            if os.path.exists(path):
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                break

        host_paths = [
            "./build/liblj_force_host.so",
            "../build/liblj_force_host.so",
        ]
        for path in host_paths:
            if os.path.exists(path):
                self.lib = ctypes.CDLL(path)
                return

        raise RuntimeError("Cannot find liblj_force_host.so")


def lj_force_numpy(positions, epsilon, sigma, cutoff):
    """
    NumPy 参考实现 - Lennard-Jones 力场计算

    Args:
        positions: [N, 3] 原子坐标
        epsilon: 势阱深度
        sigma: 零势能距离
        cutoff: 截断距离

    Returns:
        forces: [N, 3] 每个原子受到的力
        energy: 总势能
    """
    num_atoms = positions.shape[0]
    forces = np.zeros_like(positions)
    energy = 0.0

    cutoff_sq = cutoff * cutoff
    sigma6 = sigma ** 6

    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            r_vec = positions[i] - positions[j]
            r_sq = np.sum(r_vec ** 2)

            if r_sq < cutoff_sq and r_sq > 1e-10:
                r2_inv = 1.0 / r_sq
                r6_inv = r2_inv ** 3
                sigma6_r6 = sigma6 * r6_inv
                sigma12_r12 = sigma6_r6 ** 2

                # 势能
                potential = 4.0 * epsilon * (sigma12_r12 - sigma6_r6)
                energy += potential

                # 力
                force_scalar = 24.0 * epsilon * r2_inv * (2.0 * sigma12_r12 - sigma6_r6)
                f_vec = force_scalar * r_vec

                forces[i] += f_vec
                forces[j] -= f_vec  # 牛顿第三定律

    return forces, energy


def lj_force_pytorch(positions, epsilon, sigma, cutoff):
    """
    PyTorch 实现 - 需要多次内核调用

    这是 PyTorch 的典型实现方式，展示了为什么融合算子更快
    """
    import torch

    num_atoms = positions.shape[0]
    device = positions.device

    # Step 1: 计算所有原子对的距离向量 [N, N, 3]
    r_vec = positions.unsqueeze(1) - positions.unsqueeze(0)  # 内核调用 1

    # Step 2: 计算距离平方 [N, N]
    r_sq = (r_vec ** 2).sum(dim=-1)  # 内核调用 2, 3

    # Step 3: 创建掩码（排除自身和超出截断距离的原子对）
    cutoff_sq = cutoff * cutoff
    mask = (r_sq < cutoff_sq) & (r_sq > 1e-10)  # 内核调用 4, 5
    mask = mask & ~torch.eye(num_atoms, dtype=torch.bool, device=device)  # 内核调用 6

    # Step 4: 计算 LJ 势能和力（只对有效原子对）
    r_sq_safe = torch.where(mask, r_sq, torch.ones_like(r_sq))  # 内核调用 7
    r2_inv = 1.0 / r_sq_safe  # 内核调用 8
    r6_inv = r2_inv ** 3  # 内核调用 9

    sigma6 = sigma ** 6
    sigma6_r6 = sigma6 * r6_inv  # 内核调用 10
    sigma12_r12 = sigma6_r6 ** 2  # 内核调用 11

    # Step 5: 势能
    potential = 4.0 * epsilon * (sigma12_r12 - sigma6_r6)  # 内核调用 12, 13
    potential = torch.where(mask, potential, torch.zeros_like(potential))  # 内核调用 14
    energy = potential.sum() / 2.0  # 除以2避免重复计算，内核调用 15

    # Step 6: 力
    force_scalar = 24.0 * epsilon * r2_inv * (2.0 * sigma12_r12 - sigma6_r6)  # 内核调用 16, 17, 18
    force_scalar = torch.where(mask, force_scalar, torch.zeros_like(force_scalar))  # 内核调用 19

    # Step 7: 力向量
    f_vec = force_scalar.unsqueeze(-1) * r_vec  # 内核调用 20

    # Step 8: 累加每个原子受到的力
    forces = f_vec.sum(dim=1)  # 内核调用 21

    return forces, energy
