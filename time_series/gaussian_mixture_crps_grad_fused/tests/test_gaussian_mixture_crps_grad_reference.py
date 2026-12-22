# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for GaussianMixtureCrpsGradFused reference semantics."""

from __future__ import annotations

import math

import sys
from pathlib import Path

import numpy as np
import pytest

_OP_ROOT = str(Path(__file__).resolve().parents[1])
if _OP_ROOT not in sys.path:
    sys.path.insert(0, _OP_ROOT)

from reference.reference import gaussian_mixture_crps_grad_reference


def test_single_gaussian_closed_form_and_finite_diff_gradients():
    rng = np.random.default_rng(19)
    batch, num_k = 4, 3
    y = rng.normal(0.0, 1.0, size=(batch,)).astype(np.float32)
    raw_w = rng.uniform(0.2, 1.0, size=(batch, num_k))
    w = (raw_w / raw_w.sum(axis=-1, keepdims=True)).astype(np.float32)
    mu = rng.normal(0.0, 0.8, size=(batch, num_k)).astype(np.float32)
    sig = rng.uniform(0.3, 1.2, size=(batch, num_k)).astype(np.float32)

    crps, gw, gmu, gsig = gaussian_mixture_crps_grad_reference(y, w, mu, sig)
    assert np.all(crps >= 0.0)
    eps = 1e-4
    for kind, arr, grad in [("w", w, gw), ("mu", mu, gmu), ("sig", sig, gsig)]:
        idx_k = 1
        arr_p, arr_m = arr.astype(np.float64).copy(), arr.astype(np.float64).copy()
        arr_p[:, idx_k] += eps
        arr_m[:, idx_k] -= eps
        c_p = gaussian_mixture_crps_grad_reference(
            y,
            arr_p if kind == "w" else w,
            arr_p if kind == "mu" else mu,
            arr_p if kind == "sig" else sig,
        )[0]
        c_m = gaussian_mixture_crps_grad_reference(
            y,
            arr_m if kind == "w" else w,
            arr_m if kind == "mu" else mu,
            arr_m if kind == "sig" else sig,
        )[0]
        fd = (c_p - c_m) / (2.0 * eps)
        assert np.allclose(fd, grad[:, idx_k], atol=2e-3)


def test_standard_normal_zero_error_value():
    y = np.array([0.0], dtype=np.float32)
    w = np.array([[1.0]], dtype=np.float32)
    mu = np.array([[0.0]], dtype=np.float32)
    sig = np.array([[1.0]], dtype=np.float32)
    crps, _, gmu, _ = gaussian_mixture_crps_grad_reference(y, w, mu, sig)
    expected = (2.0 - math.sqrt(2.0)) / math.sqrt(2.0 * math.pi)
    assert abs(float(crps[0]) - expected) < 1e-6
    assert abs(float(gmu[0, 0])) < 1e-6


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        gaussian_mixture_crps_grad_reference(
            np.zeros((4,), dtype=np.float32),
            np.ones((4, 3), dtype=np.float32),
            np.zeros((4, 2), dtype=np.float32),
            np.ones((4, 3), dtype=np.float32),
        )
