# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for MpcBoxProjectedRolloutFused (no NPU)."""

from __future__ import annotations

import numpy as np


def mpc_box_projected_rollout(
    x0: np.ndarray,
    u_init: np.ndarray,
    state_matrix: np.ndarray,
    control_matrix: np.ndarray,
    x_ref: np.ndarray,
    q_diag: np.ndarray,
    r_diag: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    optimization: tuple[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Layouts match the Ascend C kernel.

    x0: [B, Nx]
    u_init / u_opt: [B, H, Nu]
    A: [B, Nx, Nx]
    B: [B, Nx, Nu]
    x_ref: [B, H, Nx]
    q_diag: [Nx], r_diag/u_min/u_max: [Nu]
    optimization: (number of iterations, step size)
    returns (u_opt, u0_cmd) with u0_cmd [B, Nu]
    """
    num_iters, step_size = optimization
    batch, horizon, nu = u_init.shape
    nx = x0.shape[-1]
    if state_matrix.shape != (batch, nx, nx) or control_matrix.shape != (batch, nx, nu):
        raise ValueError("incompatible dynamics shape")
    if x_ref.shape != (batch, horizon, nx):
        raise ValueError("incompatible reference shape")

    u = u_init.astype(np.float64).copy()
    q = q_diag.astype(np.float64)
    r = r_diag.astype(np.float64)
    umin = u_min.astype(np.float64)
    umax = u_max.astype(np.float64)

    for b in range(batch):
        state_batch = state_matrix[b].astype(np.float64)
        control_batch = control_matrix[b].astype(np.float64)
        xref = x_ref[b].astype(np.float64)
        for _ in range(num_iters):
            x = np.zeros((horizon + 1, nx), dtype=np.float64)
            x[0] = x0[b].astype(np.float64)
            for t in range(horizon):
                x[t + 1] = state_batch @ x[t] + control_batch @ u[b, t]

            lam = np.zeros((horizon + 1, nx), dtype=np.float64)
            lam[horizon] = q * (x[horizon] - xref[horizon - 1])

            grad_u = np.zeros((horizon, nu), dtype=np.float64)
            for t in range(horizon - 1, -1, -1):
                grad_u[t] = r * u[b, t] + control_batch.T @ lam[t + 1]
                lam[t] = q * (x[t] - xref[t]) + state_batch.T @ lam[t + 1]

            u[b] = np.clip(u[b] - step_size * grad_u, umin, umax)

    u_opt = u.astype(np.float32)
    u0 = u_opt[:, 0, :].copy()
    return u_opt, u0


# Host fixed capacity (must match mpc_box_projected_rollout_tiling.h / host.cpp)
K_MPC_MAX_HORIZON = 32
K_MPC_MAX_NX = 8
K_MPC_MAX_NU = 4
K_MPC_MAX_ITERS = 256


def host_params_accepted(
    batch: int,
    horizon: int,
    nx: int,
    nu: int,
    num_iters: int,
    step_size: float,
    *,
    pointers_ok: bool = True,
) -> bool:
    """Python mirror of host pre-launch gates (for shape harness / docs)."""
    if not pointers_ok:
        return False
    if batch <= 0 or batch > 2**31 - 1:
        return False
    if horizon <= 0 or horizon > K_MPC_MAX_HORIZON:
        return False
    if nx <= 0 or nx > K_MPC_MAX_NX:
        return False
    if nu <= 0 or nu > K_MPC_MAX_NU:
        return False
    if num_iters <= 0 or num_iters > K_MPC_MAX_ITERS:
        return False
    return bool(np.isfinite(step_size) and step_size > 0.0)
