# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""NPU smoke: the fused kernels against the NumPy reference through the PyTorch binding.

    python tests/smoke_torch_binding_npu.py <build_dir> [device_id]

Writes tests/runtime_smoke.json. The name is deliberately not test_*.py so that the x86 reference
job does not import torch_npu.
"""

import importlib.util
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
OPERATOR = HERE.parent
sys.path.insert(0, str(OPERATOR / "integration"))
import torch_binding  # noqa: E402

logger = logging.getLogger("mace_conv_tp_fused.smoke")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REFERENCE = _load(
    "mace_conv_tp_fused_reference", OPERATOR / "reference" / "reference.py"
)
MUL = REFERENCE.MUL
EDGE_COUNTS = (1, 2, 3, 4, 5, 7, 8, 9, 63, 65, 127, 1000, 4096)
# relative error budgets of the repository: energy-like outputs 1e-4, force-like gradients 1e-3
BUDGET = {"out": 1e-4, "grad_x": 1e-3, "grad_w": 1e-3, "grad_yt": 1e-3}


def _literal_cg():
    return _load("mace_conv_tp_fused_cg_values", HERE / "cg_values.py").CG


def _specs():
    """Tensor products to check: (name, irreps_in1, irreps_in2, irreps_out, paths)."""
    cg = _literal_cg()
    specs = [
        ("scalar", [(MUL, 0)], [(1, 0)], [(MUL, 0)], [(0, 0, 0, cg[(0, 0, 0)])]),
        (
            "two_blocks",
            [(MUL, 0), (MUL, 1)],
            [(1, 0)],
            [(MUL, 0), (MUL, 1)],
            [(0, 0, 0, cg[(0, 0, 0)]), (1, 0, 1, cg[(1, 0, 1)])],
        ),
        (
            "vector_fan",
            [(MUL, 1)],
            [(1, 1)],
            [(MUL, 0), (MUL, 1), (MUL, 2)],
            [
                (0, 0, 0, cg[(1, 1, 0)]),
                (0, 0, 1, cg[(1, 1, 1)]),
                (0, 0, 2, cg[(1, 1, 2)]),
            ],
        ),
    ]
    try:
        # e3nn <= 0.5 stores slice objects in constants.pt, which torch >= 2.6 refuses to unpickle
        torch.serialization.add_safe_globals([slice])
        from e3nn_adapter import clebsch_gordan_from_e3nn

        specs.append(
            (
                "mace_like",
                [(MUL, 0), (MUL, 1)],
                [(1, 0), (1, 1), (1, 2)],
                [(MUL, 0), (MUL, 1), (MUL, 1)],
                [
                    (0, 0, 0, clebsch_gordan_from_e3nn(0, 0, 0)),
                    (0, 1, 1, clebsch_gordan_from_e3nn(0, 1, 1)),
                    (1, 2, 2, clebsch_gordan_from_e3nn(1, 2, 1)),
                ],
            )
        )
    except ImportError:
        pass
    return specs


def _metrics(got, want):
    got = got.astype(np.float64)
    want = np.asarray(want, dtype=np.float64)
    scale = max(float(np.abs(want).max()), 1e-30)
    error = np.abs(got - want)
    return {
        "max_abs_err": float(error.max()),
        "max_rel_err": float(error.max() / scale),
        "nan_count": int(np.isnan(got).sum()),
    }


def _run_case(rng, device, name, plan, plan_t, idx_t, edges):
    """Run one spec at one edge count; returns the case record, its failures and the input tensors."""
    x = rng.normal(size=(edges, plan.dim_in1)).astype(np.float32)
    yt = rng.normal(size=(edges, plan.yt_len)).astype(np.float32)
    w = rng.normal(size=(edges, plan.n_paths, MUL)).astype(np.float32)
    grad_out = rng.normal(size=(edges, plan.dim_out)).astype(np.float32)
    tensors = [torch.from_numpy(v).to(device) for v in (x, yt, w)]
    grad_t = torch.from_numpy(grad_out).to(device)
    out = torch_binding.mace_conv_tp_fused_forward(
        *tensors, plan_t, idx_t, plan.dim_out
    )
    grad_x, grad_w, grad_yt = torch_binding.mace_conv_tp_fused_backward(
        grad_t, *tensors, plan_t, idx_t
    )
    got = {
        "out": out.cpu().numpy(),
        "grad_x": grad_x.cpu().numpy(),
        "grad_w": grad_w.cpu().numpy(),
        "grad_yt": grad_yt.cpu().numpy(),
    }
    want_x, want_w, want_yt = plan.backward(grad_out, x, yt, w)
    want = {
        "out": plan.forward(x, yt, w),
        "grad_x": want_x,
        "grad_w": want_w,
        "grad_yt": want_yt,
    }
    case = {"spec": name, "edges": edges, "tensors": {}}
    failures = 0
    for key, value in got.items():
        metrics = _metrics(value, want.get(key))
        case["tensors"][key] = metrics
        passed = metrics["nan_count"] == 0 and metrics["max_rel_err"] <= BUDGET.get(
            key, 0.0
        )
        failures += 0 if passed else 1
    worst = max(v["max_rel_err"] for v in case["tensors"].values())
    nan = sum(v["nan_count"] for v in case["tensors"].values())
    logger.info("%-12s edges=%5d max_rel_err=%.2e nan=%d", name, edges, worst, nan)
    return case, failures, tensors


def _rejects_non_contiguous(tensors, plan_t, idx_t, dim_out):
    """The binding must refuse an input it cannot prove; returns 1 when it does not."""
    x, yt, w = tensors
    try:
        torch_binding.mace_conv_tp_fused_forward(
            x.t().contiguous().t(), yt, w, plan_t, idx_t, dim_out
        )
    except (ValueError, RuntimeError):
        return 0
    logger.info("non-contiguous input was not rejected")
    return 1


def main(argv):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_dir = argv[1] if len(argv) > 1 else str(OPERATOR / "build")
    device = f"npu:{argv[2] if len(argv) > 2 else '0'}"
    torch.npu.set_device(device)
    torch_binding.configure(build_dir)
    rng = np.random.default_rng(20261215)
    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "cases": [],
    }
    failures = 0
    tensors, plan_t, idx_t, dim_out = None, None, None, 0
    for name, irreps_in1, irreps_in2, irreps_out, paths in _specs():
        plan = REFERENCE.build_plan(irreps_in1, irreps_in2, irreps_out, paths)
        plan_t = torch.from_numpy(plan.plan.view(np.int32).copy()).to(device)
        idx_t = torch.from_numpy(plan.idx.view(np.int32).copy()).to(device)
        dim_out = plan.dim_out
        for edges in EDGE_COUNTS:
            case, case_failures, tensors = _run_case(
                rng, device, name, plan, plan_t, idx_t, edges
            )
            report["cases"].append(case)
            failures += case_failures
    failures += _rejects_non_contiguous(tensors, plan_t, idx_t, dim_out)
    report["failures"] = failures
    (HERE / "runtime_smoke.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("failures=%d", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
