#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate and benchmark Batched Two-Sided CUSUM Alarm on Ascend 950PR."""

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
    return out, {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


class DirectCusumAlarm:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libcusum_alarm_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libcusum_alarm_kernel.so"
        ctypes.CDLL(str(kernel))
        host = ctypes.CDLL(str(build_dir / "libcusum_alarm_host.so"))
        self.fn = host.aclnnCusumAlarm
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]

    def __call__(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        drift_k: torch.Tensor,
        threshold_h: torch.Tensor,
        reset_on_alarm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len = x.shape
        s_pos = torch.empty_like(x)
        s_neg = torch.empty_like(x)
        alarms = torch.empty_like(x)
        stream = torch.npu.current_stream().npu_stream

        ret = self.fn(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(mu.data_ptr()),
            ctypes.c_void_p(drift_k.data_ptr()),
            ctypes.c_void_p(threshold_h.data_ptr()),
            ctypes.c_void_p(s_pos.data_ptr()),
            ctypes.c_void_p(s_neg.data_ptr()),
            ctypes.c_void_p(alarms.data_ptr()),
            ctypes.c_int64(batch_size),
            ctypes.c_int64(seq_len),
            ctypes.c_int32(1 if reset_on_alarm else 0),
            ctypes.c_void_p(stream),
        )
        if ret != 0:
            raise RuntimeError(f"aclnnCusumAlarm failed with code {ret}")
        return s_pos, s_neg, alarms


def run_pytorch_reference(x, mu, drift_k, threshold_h, reset_on_alarm=True):
    batch_size, seq_len = x.shape
    s_pos = torch.zeros_like(x)
    s_neg = torch.zeros_like(x)
    alarms = torch.zeros_like(x)

    cur_pos = torch.zeros(batch_size, device=x.device, dtype=torch.float32)
    cur_neg = torch.zeros(batch_size, device=x.device, dtype=torch.float32)

    for t in range(seq_len):
        diff = x[:, t] - mu
        cur_pos = torch.clamp(cur_pos + diff - drift_k, min=0.0)
        cur_neg = torch.clamp(cur_neg - diff - drift_k, min=0.0)

        alarm = (cur_pos > threshold_h) | (cur_neg > threshold_h)
        alarms[:, t] = alarm.float()
        s_pos[:, t] = cur_pos
        s_neg[:, t] = cur_neg

        if reset_on_alarm:
            cur_pos = torch.where(alarm, torch.zeros_like(cur_pos), cur_pos)
            cur_neg = torch.where(alarm, torch.zeros_like(cur_neg), cur_neg)

    return s_pos, s_neg, alarms


def create_inputs(config, device):
    batch_size, seq_len = config["B"], config["T"]
    torch.manual_seed(42)
    x = torch.randn(batch_size, seq_len, dtype=torch.float32, device=device) + 20.0
    for batch_index in range(batch_size):
        if batch_index % 2 == 0:
            start = seq_len // 4
            end = seq_len // 2
            x[batch_index, start:end] += 4.5
        else:
            start = 3 * seq_len // 4
            x[batch_index, start:] -= 5.0
    mu = torch.full((batch_size,), 20.0, dtype=torch.float32, device=device)
    drift = torch.full((batch_size,), 0.5, dtype=torch.float32, device=device)
    threshold = torch.full((batch_size,), 4.0, dtype=torch.float32, device=device)
    return x, mu, drift, threshold


def run_case(config, device, operator):
    inputs = create_inputs(config, device)
    reset = config["reset"]
    expected = run_pytorch_reference(*inputs, reset)
    actual = operator(*inputs, reset)
    torch.npu.synchronize()
    differences = [
        float((ref - result).abs().max()) for ref, result in zip(expected, actual)
    ]
    _, eager = timed(partial(run_pytorch_reference, *inputs, reset))
    _, fused = timed(partial(operator, *inputs, reset))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(differences),
            "diff_pos": differences[0],
            "diff_neg": differences[1],
            "diff_alarm": differences[2],
            "passed": precision_passed(differences, 1e-4),
        },
        "pytorch_ms": eager,
        "fused_cusum_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/cusum_alarm_benchmark_950.json")
    )
    args = parser.parse_args()
    configs = [
        {"name": "Cluster_B16_T128", "B": 16, "T": 128, "reset": True},
        {"name": "SCADA_B64_T256", "B": 64, "T": 256, "reset": True},
        {"name": "Plant_B256_T512", "B": 256, "T": 512, "reset": True},
        {"name": "Massive_B1024_T1024", "B": 1024, "T": 1024, "reset": True},
    ]
    operator = DirectCusumAlarm(args.build_dir)
    results = [run_case(config, torch.device("npu:0"), operator) for config in configs]
    data = {
        "candidate": "CusumAlarmBatchFused",
        "device": torch.npu.get_device_name(0),
        "pytorch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    require_precision_pass(results)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(__name__).info("Saved benchmark results to %s", args.output)


if __name__ == "__main__":
    main()
