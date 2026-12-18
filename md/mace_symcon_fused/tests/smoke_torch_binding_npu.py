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

logger = logging.getLogger("mace_symcon_fused.smoke")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REFERENCE = _load(
    "mace_symcon_fused_reference", OPERATOR / "reference" / "reference.py"
)
ELL = REFERENCE.ELL
C = REFERENCE.C
ROW_COUNTS = (1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 1000, 1272)
# relative error budgets of the repository: energy-like outputs 1e-4, force-like gradients 1e-3
BUDGET = {"out": 1e-4, "grad_xt": 1e-3}
# (name, n_elem, d_out, features per degree, U matrices without the w axis)
SPECS = (
    ("scalar", 2, 1, (2, 5, 7), True),
    ("vector", 10, 3, (3, 6, 8), False),
)


def _plan(rng, n_elem, d_out, features, squeezed):
    """A random plan and the same plan with the coefficients rounded to float32."""
    head = () if squeezed else (d_out,)
    u = [
        rng.normal(size=head + (ELL,) * legs + (k,))
        for legs, k in zip((1, 2, 3), features)
    ]
    w = [rng.normal(size=(n_elem, k, C)) for k in features]
    plan = REFERENCE.build_plan(*u, *w)
    rounded = REFERENCE.Plan(
        plan.a.astype(np.float32).astype(np.float64), plan.d_out, plan.n_elem
    )
    return plan, rounded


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


def _run_case(rng, device, name, plan, rounded, a, rows):
    """Run one spec at one row count; returns the case record and its failures."""
    n_elem = plan.n_elem
    element = rng.integers(n_elem, size=rows)
    eoff = np.concatenate(
        [[0], np.cumsum(np.bincount(element, minlength=n_elem))]
    ).astype(np.int32)
    xt = rng.normal(size=(ELL, rows, C)).astype(np.float32)
    grad_out = rng.normal(size=(rows, plan.d_out, C)).astype(np.float32)
    xt_t = torch.from_numpy(xt).to(device)
    grad_t = torch.from_numpy(grad_out).to(device)
    eoff_t = torch.from_numpy(eoff).to(device)
    out = torch_binding.mace_symcon_fused_forward(xt_t, eoff_t, a)
    grad_xt = torch_binding.mace_symcon_fused_backward(xt_t, grad_t, eoff_t, a)
    got = {"out": out.cpu().numpy(), "grad_xt": grad_xt.cpu().numpy()}
    want = {
        "out": REFERENCE.symcon_forward(xt, eoff, rounded),
        "grad_xt": REFERENCE.symcon_backward(xt, grad_out, eoff, rounded),
    }
    case = {"spec": name, "rows": rows, "tensors": {}}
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
    logger.info("%-8s rows=%5d max_rel_err=%.2e nan=%d", name, rows, worst, nan)
    return case, failures, (xt_t, eoff_t, a)


def _rejects_non_contiguous(xt_t, eoff_t, a):
    """The binding must refuse an input it cannot prove; returns 1 when it does not."""
    try:
        torch_binding.mace_symcon_fused_forward(xt_t.transpose(0, 1), eoff_t, a)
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
    last = None
    for name, n_elem, d_out, features, squeezed in SPECS:
        plan, rounded = _plan(rng, n_elem, d_out, features, squeezed)
        a = torch.from_numpy(plan.a.astype(np.float32)).to(device)
        for rows in ROW_COUNTS:
            case, case_failures, last = _run_case(
                rng, device, name, plan, rounded, a, rows
            )
            report["cases"].append(case)
            failures += case_failures
    failures += _rejects_non_contiguous(*last)
    report["failures"] = failures
    (HERE / "runtime_smoke.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("failures=%d", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
