# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Operator-level benchmark: the fused symmetric contraction against MACE's torch fallback on NPU.

    python tests/benchmark_mace_symcon_fused.py <build_dir> [device_id] [rows ...]

The two contractions are the ``symmetric_contractions`` blocks of MACE-OFF24_medium (products.0 and
products.1) with randomly initialised weights; the baseline is MACE's pure-torch fallback running
eagerly on the same device. Timing scope: inputs already on the device, one forward plus one
backward (including the row sort by element and the layout changes), synchronized wall clock,
median of the repeats; H2D/D2H excluded. Writes tests/benchmark_mace_symcon_fused.json.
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

from integration.module import fused_symcon  # noqa: E402
from integration.torch_binding import configure  # noqa: E402

logger = logging.getLogger("mace_symcon_fused.benchmark")

# one entry per MACE-OFF24 block: the block name, its input irreps and its output irreps
SPECS = (
    ("products_0", "128x0e+128x1o+128x2e+128x3o", "128x0e+128x1o"),
    ("products_1", "128x0e+128x1o+128x2e+128x3o", "128x0e"),
)
REPEATS = 10
WARMUP = 3
NUM_ELEMENTS = 10  # MACE-OFF24 has ten chemical elements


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


def run(module, x, y):
    x.grad = None
    out = module(x, y)
    out.backward(torch.ones_like(out))
    return out.detach(), x.grad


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


def _measure(name, sc, fused, rows, rng, device):
    """Time both paths on one row count and compare their outputs and gradients."""
    n_elem = fused.plans[0][2]
    x = _random_tensor(rng, (rows, 128, 16), device)
    x.requires_grad_(True)
    element = rng.integers(n_elem, size=rows)
    y = torch.zeros((rows, n_elem), device=device)
    y[torch.arange(rows, device=device), torch.from_numpy(element).to(device)] = 1.0
    eager = run(sc, x, y)
    custom = run(fused, x, y)
    eager_ms = timed(lambda: run(sc, x, y))
    fused_ms = timed(lambda: run(fused, x, y))
    return {
        "spec": name,
        "rows": rows,
        "eager_ms": eager_ms,
        "fused_ms": fused_ms,
        "speedup": eager_ms / fused_ms,
        "max_abs_err": {
            "out": max_abs(custom[0], eager[0]),
            "grad_x": max_abs(custom[1], eager[1]),
        },
    }


def main(argv):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.serialization.add_safe_globals(
        [slice]
    )  # e3nn <= 0.5 constants.pt under torch >= 2.6
    from mace.modules.symmetric_contraction import SymmetricContraction

    build_dir = argv[1] if len(argv) > 1 else str(OPERATOR / "build")
    device = f"npu:{argv[2] if len(argv) > 2 else '0'}"
    row_counts = [int(v) for v in argv[3:]] or [1272, 3072]
    torch.npu.set_device(device)
    configure(build_dir)
    rng = np.random.default_rng(20261215)
    report = _environment(device)
    for name, irreps_in, irreps_out in SPECS:
        sc = SymmetricContraction(
            irreps_in=irreps_in,
            irreps_out=irreps_out,
            correlation=3,
            num_elements=NUM_ELEMENTS,
        ).to(device)
        fused = fused_symcon(sc, device)
        if fused is None:
            logger.info("%s: plan not supported, skipped", name)
            continue
        for rows in row_counts:
            row = _measure(name, sc, fused, rows, rng, device)
            report["rows"].append(row)
            errors = " ".join(f"{k}={v:.1e}" for k, v in row["max_abs_err"].items())
            logger.info(
                "%-11s rows=%5d eager %8.3f ms  fused %8.3f ms  speedup %5.2fx  max_abs_err %s",
                name,
                rows,
                row["eager_ms"],
                row["fused_ms"],
                row["speedup"],
                errors,
            )
    (HERE / "benchmark_mace_symcon_fused.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
