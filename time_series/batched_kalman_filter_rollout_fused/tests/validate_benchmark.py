#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate and benchmark Batched Kalman Filter Rollout on Ascend 950PR."""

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

import torch
import torch_npu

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


class DirectBatchedKalmanFilter:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libbatched_kalman_filter_rollout_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libbatched_kalman_filter_rollout_kernel.so"
        ctypes.CDLL(str(kernel))
        host = ctypes.CDLL(str(build_dir / "libbatched_kalman_filter_rollout_host.so"))
        self.fn = host.aclnnBatchedKalmanFilterRollout
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = (
            [ctypes.c_void_p] * 11 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
        )

    def __call__(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        x0: torch.Tensor,
        initial_covariance: torch.Tensor,
        transition_matrix: torch.Tensor,
        control_matrix: torch.Tensor,
        observation_matrix: torch.Tensor,
        process_noise: torch.Tensor,
        measurement_noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, observation_size = z.shape
        state_size = x0.shape[1]
        control_size = u.shape[2] if u is not None else 0
        x_out = torch.empty(
            batch_size, seq_len, state_size, dtype=torch.float32, device=z.device
        )
        covariance_out = torch.empty(
            batch_size,
            seq_len,
            state_size,
            state_size,
            dtype=torch.float32,
            device=z.device,
        )
        stream = torch.npu.current_stream().npu_stream
        u_ptr = ctypes.c_void_p(u.data_ptr()) if u is not None else ctypes.c_void_p(0)
        b_mat_ptr = (
            ctypes.c_void_p(control_matrix.data_ptr())
            if control_matrix is not None
            else ctypes.c_void_p(0)
        )
        ret = self.fn(
            ctypes.c_void_p(z.data_ptr()),
            u_ptr,
            ctypes.c_void_p(x0.data_ptr()),
            ctypes.c_void_p(initial_covariance.data_ptr()),
            ctypes.c_void_p(transition_matrix.data_ptr()),
            b_mat_ptr,
            ctypes.c_void_p(observation_matrix.data_ptr()),
            ctypes.c_void_p(process_noise.data_ptr()),
            ctypes.c_void_p(measurement_noise.data_ptr()),
            ctypes.c_void_p(x_out.data_ptr()),
            ctypes.c_void_p(covariance_out.data_ptr()),
            ctypes.c_int64(batch_size),
            ctypes.c_int64(seq_len),
            ctypes.c_int64(state_size),
            ctypes.c_int64(observation_size),
            ctypes.c_int64(control_size),
            ctypes.c_void_p(stream),
        )
        if ret != 0:
            raise RuntimeError(
                f"aclnnBatchedKalmanFilterRollout failed with code {ret}"
            )
        return (x_out, covariance_out)


def run_pytorch_reference(
    z,
    u,
    x0,
    initial_covariance,
    transition_matrix,
    control_matrix,
    observation_matrix,
    process_noise,
    measurement_noise,
):
    _batch_size, seq_len, observation_size = z.shape
    state_size = x0.shape[1]
    control_size = u.shape[2] if u is not None else 0
    x = x0.clone()
    covariance = initial_covariance.clone()
    x_out = []
    covariance_out = []
    eye_x = torch.eye(state_size, dtype=x.dtype, device=x.device)
    regularized_noise = measurement_noise + 1e-06 * torch.eye(
        observation_size, dtype=x.dtype, device=x.device
    )
    for t in range(seq_len):
        zt = z[:, t, :]
        ut = u[:, t, :] if u is not None else None
        x_pred = x @ transition_matrix.t()
        if ut is not None and control_size > 0:
            x_pred = x_pred + ut @ control_matrix.t()
        covariance_pred = (
            transition_matrix @ covariance @ transition_matrix.t() + process_noise
        )
        y = zt - x_pred @ observation_matrix.t()
        innovation_covariance = (
            observation_matrix @ covariance_pred @ observation_matrix.t()
            + regularized_noise
        )
        cross_covariance = covariance_pred @ observation_matrix.t()
        innovation_inverse = torch.linalg.inv(innovation_covariance)
        gain = cross_covariance @ innovation_inverse
        x = x_pred + (gain @ y.unsqueeze(-1)).squeeze(-1)
        update = eye_x - gain @ observation_matrix
        covariance = update @ covariance_pred @ update.transpose(
            -1, -2
        ) + gain @ regularized_noise @ gain.transpose(-1, -2)
        x_out.append(x)
        covariance_out.append(covariance)
    return (torch.stack(x_out, dim=1), torch.stack(covariance_out, dim=1))


def make_matrices(device, state_size, observation_size, control_size):
    dt = 0.1
    transition = torch.eye(state_size, dtype=torch.float32, device=device)
    for i in range(observation_size):
        transition[i, i + observation_size] = dt
    control = torch.zeros(state_size, control_size, dtype=torch.float32, device=device)
    for i in range(control_size):
        control[i, i] = 0.5 * dt * dt
        control[i + control_size, i] = dt
    observation = torch.eye(state_size, dtype=torch.float32, device=device)[
        :observation_size
    ]
    process = torch.eye(state_size, dtype=torch.float32, device=device) * 0.01
    measurement = torch.eye(observation_size, dtype=torch.float32, device=device) * 0.1
    return {
        "F": transition,
        "B_mat": control,
        "H": observation,
        "Q": process,
        "R": measurement,
    }


def make_configs(device):
    configs = []
    for batch, length, dx, dz, du in [
        (16, 32, 2, 1, 1),
        (64, 32, 2, 1, 1),
        (16, 32, 4, 2, 2),
        (64, 64, 4, 2, 2),
    ]:
        name = f"{dz}D_B{batch}_T{length}"
        configs.append(
            dict(
                name=name,
                B=batch,
                T=length,
                Dx=dx,
                Dz=dz,
                Du=du,
                **make_matrices(device, dx, dz, du),
            )
        )
    return configs


def create_inputs(cfg, device):
    batch_size, seq_len, state_size, observation_size, control_size = (
        cfg["B"],
        cfg["T"],
        cfg["Dx"],
        cfg["Dz"],
        cfg["Du"],
    )
    torch.manual_seed(42)
    z = (
        torch.randn(
            batch_size, seq_len, observation_size, dtype=torch.float32, device=device
        )
        * 2.0
        + 5.0
    )
    u = (
        torch.randn(
            batch_size, seq_len, control_size, dtype=torch.float32, device=device
        )
        * 0.5
    )
    x0 = torch.zeros(batch_size, state_size, dtype=torch.float32, device=device)
    initial_covariance = (
        torch.eye(state_size, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .repeat(batch_size, 1, 1)
    )
    return z, u, x0, initial_covariance


def report_case(cfg, timings, errors):
    eager_timing, custom_timing = timings
    diff_x, diff_covariance = errors
    max_diff = max(diff_x, diff_covariance)
    speedup = eager_timing["median_ms"] / custom_timing["median_ms"]
    batch_size, seq_len, state_size, observation_size, control_size = (
        cfg["B"],
        cfg["T"],
        cfg["Dx"],
        cfg["Dz"],
        cfg["Du"],
    )
    logger.info(
        "Config: %s (B=%s, T=%s, Dx=%s, Dz=%s) | PyTorch: %.3f ms, "
        "Fused Kalman: %.3f ms | Speedup: %.2fx | Max Diff: %.3e",
        cfg["name"],
        batch_size,
        seq_len,
        state_size,
        observation_size,
        eager_timing["median_ms"],
        custom_timing["median_ms"],
        speedup,
        max_diff,
    )
    return {
        "config": {
            "name": cfg["name"],
            "B": batch_size,
            "T": seq_len,
            "Dx": state_size,
            "Dz": observation_size,
            "Du": control_size,
        },
        "precision": {
            "max_abs_diff": max_diff,
            "diff_x": diff_x,
            "diff_P": diff_covariance,
            "passed": precision_passed((diff_x, diff_covariance), 0.0001),
        },
        "pytorch_ms": eager_timing,
        "fused_kalman_ms": custom_timing,
        "speedup": speedup,
    }


def run_case(cfg, operator, device):
    (
        transition_matrix,
        control_matrix,
        observation_matrix,
        process_noise,
        measurement_noise,
    ) = (cfg["F"], cfg["B_mat"], cfg["H"], cfg["Q"], cfg["R"])
    z, u, x0, initial_covariance = create_inputs(cfg, device)
    inputs = (
        z,
        u,
        x0,
        initial_covariance,
        transition_matrix,
        control_matrix,
        observation_matrix,
        process_noise,
        measurement_noise,
    )
    ref_call = partial(run_pytorch_reference, *inputs)
    custom_call = partial(operator, *inputs)
    ref_x, reference_covariance = ref_call()
    cust_x, custom_covariance = custom_call()
    torch.npu.synchronize()
    diff_x = float((ref_x - cust_x).abs().max())
    diff_covariance = float((reference_covariance - custom_covariance).abs().max())
    _, eager_timing = timed(ref_call)
    _, custom_timing = timed(custom_call)
    return report_case(cfg, (eager_timing, custom_timing), (diff_x, diff_covariance))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/workspace/kalman_rollout_benchmark_950.json"),
    )
    args = parser.parse_args()
    device = torch.device("npu:0")
    operator = DirectBatchedKalmanFilter(args.build_dir)
    configs = make_configs(device)
    logger.info(
        "================================================================================"
    )
    logger.info(
        "Ascend 950PR Batched Kalman Filter Rollout Benchmark (Fused vs PyTorch)"
    )
    logger.info(
        "================================================================================"
    )
    results = []
    results = [run_case(cfg, operator, device) for cfg in configs]
    output_data = {
        "candidate": "BatchedKalmanFilterRolloutFused",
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
