#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate and benchmark the fused Batched MPC Box-Projected Rollout operator."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import statistics
import sys
import time
from functools import partial
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_evidence import precision_passed, require_precision_pass

logger = logging.getLogger(__name__)


def timed(fn, warmup=5, repeat=15):
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(repeat):
            start = time.perf_counter()
            out = fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
    return (
        out,
        {
            "median_ms": statistics.median(samples),
            "mean_ms": statistics.mean(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
            "samples_ms": samples,
        },
    )


class DirectMpcBoxProjectedRollout:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libmpc_box_projected_rollout_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libmpc_box_projected_rollout_kernel.so"
        ctypes.CDLL(str(kernel))
        host_path = build_dir / "libmpc_box_projected_rollout_host.so"
        if not host_path.is_file():
            host_path = build_dir / "time_series" / "mpc_box_projected_rollout_fused" / host_path.name
        host = ctypes.CDLL(str(host_path))
        self.fn = host.aclnnMpcBoxProjectedRollout
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p] * 11 + [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]

    def __call__(
        self,
        x0: torch.Tensor,
        u_init: torch.Tensor,
        state_matrix: torch.Tensor,
        control_matrix: torch.Tensor,
        x_ref: torch.Tensor,
        q_diag: torch.Tensor,
        r_diag: torch.Tensor,
        u_min: torch.Tensor,
        u_max: torch.Tensor,
        optimization: tuple[int, float],
    ):
        num_iters, step_size = optimization
        batch, horizon, nu = u_init.shape
        nx = x0.shape[1]
        u_opt = torch.empty_like(u_init)
        u0_cmd = torch.empty(batch, nu, dtype=torch.float32, device=x0.device)
        stream = torch.npu.current_stream().npu_stream
        ret = self.fn(
            ctypes.c_void_p(x0.data_ptr()),
            ctypes.c_void_p(u_init.data_ptr()),
            ctypes.c_void_p(state_matrix.data_ptr()),
            ctypes.c_void_p(control_matrix.data_ptr()),
            ctypes.c_void_p(x_ref.data_ptr()),
            ctypes.c_void_p(q_diag.data_ptr()),
            ctypes.c_void_p(r_diag.data_ptr()),
            ctypes.c_void_p(u_min.data_ptr()),
            ctypes.c_void_p(u_max.data_ptr()),
            ctypes.c_void_p(u_opt.data_ptr()),
            ctypes.c_void_p(u0_cmd.data_ptr()),
            ctypes.c_int64(batch),
            ctypes.c_int64(horizon),
            ctypes.c_int64(nx),
            ctypes.c_int64(nu),
            ctypes.c_int32(num_iters),
            ctypes.c_float(step_size),
            ctypes.c_void_p(stream),
        )
        if ret != 0:
            raise RuntimeError(f"aclnnMpcBoxProjectedRollout failed with code {ret}")
        return (u_opt, u0_cmd)


def run_pytorch_reference(
    x0,
    u_init,
    state_matrix,
    control_matrix,
    x_ref,
    q_diag,
    r_diag,
    u_min,
    u_max,
    optimization,
):
    num_iters, step_size = optimization
    _batch_size, horizon, _control_size = u_init.shape
    u = u_init.clone()
    for _ in range(num_iters):
        x_traj = [x0]
        curr_x = x0
        for t in range(horizon):
            next_x = torch.bmm(
                curr_x.unsqueeze(1), state_matrix.transpose(1, 2)
            ).squeeze(1) + torch.bmm(
                u[:, t, :].unsqueeze(1), control_matrix.transpose(1, 2)
            ).squeeze(1)
            x_traj.append(next_x)
            curr_x = next_x
        lambda_traj = [None] * (horizon + 1)
        diff_horizon = x_traj[horizon] - x_ref[:, horizon - 1, :]
        lambda_traj[horizon] = diff_horizon * q_diag
        grad_u = torch.empty_like(u)
        for t in range(horizon - 1, -1, -1):
            lam_next = lambda_traj[t + 1]
            grad_u[:, t, :] = u[:, t, :] * r_diag + torch.bmm(
                lam_next.unsqueeze(1), control_matrix
            ).squeeze(1)
            diff_t = x_traj[t] - x_ref[:, t, :]
            lambda_traj[t] = diff_t * q_diag + torch.bmm(
                lam_next.unsqueeze(1), state_matrix
            ).squeeze(1)
        u = u - step_size * grad_u
        u = torch.clamp(u, min=u_min, max=u_max)
    return (u, u[:, 0, :])


def create_problem(cfg, device):
    batch_size, horizon, state_size, control_size = (
        cfg["B"],
        cfg["H"],
        cfg["Nx"],
        cfg["Nu"],
    )
    torch.manual_seed(42)
    x0 = torch.randn(batch_size, state_size, dtype=torch.float32, device=device) * 0.5
    u_init = torch.zeros(
        batch_size, horizon, control_size, dtype=torch.float32, device=device
    )
    state_matrix = (
        torch.eye(state_size, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
        * 0.95
        + torch.randn(batch_size, state_size, state_size, device=device) * 0.02
    )
    control_matrix = (
        torch.randn(
            batch_size, state_size, control_size, dtype=torch.float32, device=device
        )
        * 0.1
        + 0.2
    )
    x_ref = torch.zeros(
        batch_size, horizon, state_size, dtype=torch.float32, device=device
    )
    q_diag = torch.ones(state_size, dtype=torch.float32, device=device) * 2.0
    r_diag = torch.ones(control_size, dtype=torch.float32, device=device) * 0.1
    u_min = torch.full((control_size,), -1.0, dtype=torch.float32, device=device)
    u_max = torch.full((control_size,), 1.0, dtype=torch.float32, device=device)
    problem = (
        x0,
        u_init,
        state_matrix,
        control_matrix,
        x_ref,
        q_diag,
        r_diag,
        u_min,
        u_max,
    )
    return problem


def log_case(cfg, eager_timing, custom_timing, speedup, max_diff):
    batch_size, horizon, state_size, control_size = (
        cfg["B"],
        cfg["H"],
        cfg["Nx"],
        cfg["Nu"],
    )
    num_iters = cfg["iters"]
    logger.info(
        "B=%s, H=%s, Nx=%s, Nu=%s, iters=%s | PyTorch: %.3f ms, "
        "Fused MPC: %.3f ms | Speedup: %.2fx | Max Diff: %.3e",
        batch_size,
        horizon,
        state_size,
        control_size,
        num_iters,
        eager_timing["median_ms"],
        custom_timing["median_ms"],
        speedup,
        max_diff,
    )


def run_case(cfg, operator, device):
    num_iters, step_size = (cfg["iters"], cfg["step"])
    problem = create_problem(cfg, device)
    optimization = (num_iters, step_size)
    ref_call = partial(run_pytorch_reference, *problem, optimization)
    custom_call = partial(operator, *problem, optimization)
    ref_u, ref_u0 = ref_call()
    cust_u, cust_u0 = custom_call()
    torch.npu.synchronize()
    diff_u = float((ref_u - cust_u).abs().max())
    diff_u0 = float((ref_u0 - cust_u0).abs().max())
    max_diff = max(diff_u, diff_u0)
    _, eager_timing = timed(ref_call)
    _, custom_timing = timed(custom_call)
    speedup = eager_timing["median_ms"] / custom_timing["median_ms"]
    log_case(cfg, eager_timing, custom_timing, speedup, max_diff)
    return {
        "config": cfg,
        "precision": {
            "max_abs_diff": max_diff,
            "diff_u": diff_u,
            "diff_u0": diff_u0,
            "passed": precision_passed((diff_u, diff_u0), 0.0001),
        },
        "pytorch_ms": eager_timing,
        "fused_mpc_ms": custom_timing,
        "speedup": speedup,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output", type=Path, default=Path("/workspace/mpc_benchmark_950.json")
    )
    args = parser.parse_args()
    if torch is None or torch_npu is None:
        raise RuntimeError("PyTorch and torch_npu are required to run NPU validation.")
    device = torch.device("npu:0")
    operator = DirectMpcBoxProjectedRollout(args.build_dir)
    test_configs = [
        {"B": 4, "H": 10, "Nx": 2, "Nu": 1, "iters": 10, "step": 0.05},
        {"B": 16, "H": 10, "Nx": 2, "Nu": 1, "iters": 10, "step": 0.05},
        {"B": 32, "H": 16, "Nx": 4, "Nu": 2, "iters": 10, "step": 0.02},
        {"B": 64, "H": 16, "Nx": 4, "Nu": 2, "iters": 10, "step": 0.02},
    ]
    results = []
    logger.info(
        "================================================================================"
    )
    logger.info(
        "Ascend 950PR Batched MPC Box-Projected Rollout Benchmark (Fused vs PyTorch)"
    )
    logger.info(
        "================================================================================"
    )
    results = [run_case(cfg, operator, device) for cfg in test_configs]
    output_data = {
        "candidate": "MpcBoxProjectedRolloutFused",
        "device": torch.npu.get_device_name(0),
        "pytorch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    require_precision_pass(results)
    logger.info(f"\nSaved benchmark results to {args.output}")


if __name__ == "__main__":
    main()
