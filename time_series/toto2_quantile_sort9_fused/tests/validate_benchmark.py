#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate and benchmark Toto2QuantileSort9 (self-contained; no campaign screen import)."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


def timed(function, warmup=5, repeat=15):
    with torch.inference_mode():
        for _ in range(warmup):
            output = function()
        torch.npu.synchronize()
        samples = []
        for _ in range(repeat):
            start = time.perf_counter()
            output = function()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
    return output, {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


class DirectOperator:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libtoto2_quantile_sort9_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libtoto2_quantile_sort9_kernel.so"
        ctypes.CDLL(str(kernel))
        library = ctypes.CDLL(str(build_dir / "libtoto2_quantile_sort9_host.so"))
        self.function = library.aclnnToto2QuantileSort9
        self.function.restype = ctypes.c_int32
        self.function.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]

    def __call__(self, values, output):
        groups = values.numel() // 9
        status = self.function(
            values.data_ptr(),
            output.data_ptr(),
            groups,
            torch.npu.current_stream().npu_stream,
        )
        if status != 0:
            raise RuntimeError(f"aclnnToto2QuantileSort9 status={status}")
        return output


def run_case(operator, batch, variates, horizon):
    torch.manual_seed(20260727 + batch + variates + horizon)
    values = torch.randn(9, batch, variates, horizon, device="npu")
    # Operator expects [9, groups] contiguous layout
    flat = values.reshape(9, -1).contiguous()
    output = torch.empty_like(flat)
    reference, framework = timed(lambda: flat.sort(dim=0).values)
    actual, custom = timed(lambda: operator(flat, output))
    custom["max_abs_diff"] = float((reference - actual).abs().max())
    custom["bitwise_equal"] = bool(
        torch.equal(
            reference.cpu().contiguous().view(torch.uint8),
            actual.cpu().contiguous().view(torch.uint8),
        )
    )
    return {
        "shape": {
            "K": 9,
            "B": batch,
            "V": variates,
            "H": horizon,
            "groups": batch * variates * horizon,
        },
        "framework_eager": framework,
        "custom": custom,
        "speedup_vs_eager": framework["median_ms"] / custom["median_ms"],
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases", nargs="+", default=("4,7,96", "16,32,768", "32,117,1024")
    )
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    torch.npu.set_device("npu:0")
    operator = DirectOperator(args.build_dir)
    payload = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.npu.get_device_name(0),
        "candidate": "Toto2QuantileSort9",
        "results": [
            run_case(operator, *(int(x) for x in case.split(",")))
            for case in args.cases
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logging.getLogger(__name__).info("%s", json.dumps(payload))
    if any(not result["custom"]["bitwise_equal"] for result in payload["results"]):
        raise SystemExit("Toto2 precision check failed; inspect the saved results")


if __name__ == "__main__":
    main()
