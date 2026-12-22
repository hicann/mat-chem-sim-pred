# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU reference & finite-difference tests for QuantileHuberMonotonicRearrangeGradFused ([Q, M])."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "_ref_quantile_huber",
    Path(__file__).resolve().parents[1] / "reference" / "reference.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
quantile_huber_monotonic_rearrange_grad_reference = (
    _MOD.quantile_huber_monotonic_rearrange_grad_reference
)


def test_monotonicity_and_finite_difference_gradient():
    rng = np.random.default_rng(20261116)
    q, m = 9, 7
    base = np.linspace(-1.6, 1.6, q, dtype=np.float32)
    raw = np.zeros((q, m), dtype=np.float32)
    for col in range(m):
        perm = rng.permutation(q)
        raw[:, col] = base[perm] + rng.uniform(-0.08, 0.08, size=(q,)).astype(np.float32)
    targets = rng.normal(0.0, 0.9, size=(m,)).astype(np.float32)
    levels = np.linspace(0.1, 0.9, q, dtype=np.float32)
    kappa = 0.25

    rearr, grad_raw, loss = quantile_huber_monotonic_rearrange_grad_reference(
        raw, targets, levels, huber_kappa=kappa
    )
    assert rearr.shape == (q, m)
    assert grad_raw.shape == (q, m)
    assert loss.shape == (m,)
    assert np.all(np.diff(rearr, axis=0) >= -1e-7)

    delta = 1.0e-3
    num_grad = np.zeros_like(grad_raw, dtype=np.float64)
    for j in range(q):
        for col in range(m):
            rp = raw.copy()
            rm = raw.copy()
            rp[j, col] += delta
            rm[j, col] -= delta
            _, _, lp = quantile_huber_monotonic_rearrange_grad_reference(
                rp, targets, levels, huber_kappa=kappa
            )
            _, _, lm = quantile_huber_monotonic_rearrange_grad_reference(
                rm, targets, levels, huber_kappa=kappa
            )
            num_grad[j, col] = (float(lp[col]) - float(lm[col])) / (2.0 * delta)

    np.testing.assert_allclose(grad_raw, num_grad, rtol=2e-3, atol=2e-4)


def test_stable_tie_handling_and_zero_residual():
    raw = np.array([[0.5], [0.5], [-0.2], [0.5]], dtype=np.float32)
    targets = np.array([0.5], dtype=np.float32)
    levels = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    rearr, grad_raw, loss = quantile_huber_monotonic_rearrange_grad_reference(
        raw, targets, levels, huber_kappa=0.1
    )
    np.testing.assert_allclose(rearr[:, 0], np.array([-0.2, 0.5, 0.5, 0.5], dtype=np.float32))
    assert float(grad_raw[2, 0]) < 0.0
    np.testing.assert_allclose(grad_raw[[0, 1, 3], 0], 0.0, atol=1e-7)
    assert float(loss[0]) > 0.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        quantile_huber_monotonic_rearrange_grad_reference(
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
        )
