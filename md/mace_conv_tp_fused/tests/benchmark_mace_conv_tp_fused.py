# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Operator-level benchmark: the fused conv_tp against the e3nn eager tensor product on NPU.

    python tests/benchmark_mace_conv_tp_fused.py <build_dir> [device_id] [edges ...]

The two tensor products are the ``conv_tp`` blocks of MACE-OFF24_medium (interaction 0 and 1);
the baseline is ``e3nn.o3.TensorProduct`` running eagerly on the same device with random inputs.
Timing scope: inputs already on the device, one forward plus one backward (including the
edge-attribute contraction and the host-side matmuls), synchronized wall clock, median of the
repeats; H2D/D2H excluded. Writes tests/benchmark_mace_conv_tp_fused.json.
"""

import json
import logging
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
OPERATOR = HERE.parent
sys.path.insert(0, str(OPERATOR))

from integration.module import fused_conv_tp  # noqa: E402
from integration.torch_binding import configure  # noqa: E402

logger = logging.getLogger("mace_conv_tp_fused.benchmark")

# (name, irreps_in1, irreps_in2, irreps_out, (i_in1, i_in2, i_out) per path)
SPECS = [
    (
        "interaction_0",
        "128x0e",
        "1x0e+1x1o+1x2e+1x3o",
        "128x0e+128x1o+128x2e+128x3o",
        ((0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 3)),
    ),
    (
        "interaction_1",
        "128x0e+128x1o",
        "1x0e+1x1o+1x2e+1x3o",
        "128x0e+128x0e+128x1o+128x1o+128x1o+128x2e+128x2e+128x2e+128x3o+128x3o",
        (
            (0, 0, 0),
            (1, 1, 1),
            (0, 1, 2),
            (1, 0, 3),
            (1, 2, 4),
            (0, 2, 5),
            (1, 1, 6),
            (1, 3, 7),
            (0, 3, 8),
            (1, 2, 9),
        ),
    ),
]
REPEATS = 10
WARMUP = 3


def timed(step, repeats=REPEATS, warmup=WARMUP):
    for _ in range(warmup):
        step()
    samples = []
    for _ in range(repeats):
        torch.npu.synchronize()
        start = time.perf_counter()
        step()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def run(module, x, y, w, grad_out):
    for tensor in (x, y, w):
        tensor.grad = None
    out = module(x, y, w)
    out.backward(grad_out)
    return out.detach(), x.grad, y.grad, w.grad


def max_abs(left, right):
    return float((left - right).abs().max().item())


def _random_tensor(rng, shape, device):
    values = rng.normal(size=shape).astype(np.float32)
    return torch.from_numpy(values).to(device)


def _environment(device):
    return {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": torch.npu.get_device_name(torch.npu.current_device()),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "cann": getattr(torch.version, "cann", None),
        "dtype": "float32",
        "scope": "resident_e2e: forward + backward, H2D/D2H excluded",
        "repeats": REPEATS,
        "rows": [],
    }


def _measure(name, tp, fused, edges, rng, device):
    """Time both paths on one edge count and compare their outputs and gradients."""
    x = _random_tensor(rng, (edges, tp.irreps_in1.dim), device)
    y = _random_tensor(rng, (edges, tp.irreps_in2.dim), device)
    w = _random_tensor(rng, (edges, tp.weight_numel), device)
    for tensor in (x, y, w):
        tensor.requires_grad_(True)
    grad_out = _random_tensor(rng, (edges, tp.irreps_out.dim), device)
    eager = run(tp, x, y, w, grad_out)
    custom = run(fused, x, y, w, grad_out)
    eager_ms = timed(lambda: run(tp, x, y, w, grad_out))
    fused_ms = timed(lambda: run(fused, x, y, w, grad_out))
    keys = ("out", "grad_x", "grad_y", "grad_w")
    return {
        "spec": name,
        "edges": edges,
        "dim_in1": tp.irreps_in1.dim,
        "dim_out": tp.irreps_out.dim,
        "e3nn_ms": eager_ms,
        "fused_ms": fused_ms,
        "speedup": eager_ms / fused_ms,
        "max_abs_err": {
            key: max_abs(custom[i], eager[i]) for i, key in enumerate(keys)
        },
    }


def main(argv):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.serialization.add_safe_globals(
        [slice]
    )  # e3nn <= 0.5 constants.pt under torch >= 2.6
    from e3nn.o3 import Irreps, TensorProduct

    build_dir = argv[1] if len(argv) > 1 else str(OPERATOR / "build")
    device = f"npu:{argv[2] if len(argv) > 2 else '0'}"
    edge_counts = [int(v) for v in argv[3:]] or [54986, 109980]
    torch.npu.set_device(device)
    configure(build_dir)
    rng = np.random.default_rng(20261215)
    report = _environment(device)
    for name, in1, in2, out, paths in SPECS:
        tp = TensorProduct(
            Irreps(in1),
            Irreps(in2),
            Irreps(out),
            [(a, b, c, "uvu", True) for a, b, c in paths],
            shared_weights=False,
            internal_weights=False,
        ).to(device)
        fused = fused_conv_tp(tp, device)
        if fused is None:
            logger.info("%s: plan not supported, skipped", name)
            continue
        for edges in edge_counts:
            row = _measure(name, tp, fused, edges, rng, device)
            report["rows"].append(row)
            errors = " ".join(f"{k}={v:.1e}" for k, v in row["max_abs_err"].items())
            logger.info(
                "%-14s E=%7d e3nn %8.3f ms  fused %8.3f ms  speedup %5.2fx  max_abs_err %s",
                name,
                edges,
                row["e3nn_ms"],
                row["fused_ms"],
                row["speedup"],
                errors,
            )
    (HERE / "benchmark_mace_conv_tp_fused.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
