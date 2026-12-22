# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for GatedDeltanetChunkScanFused golden NumPy reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_REF_MOD = _load_module("gated_deltanet_ref", ROOT / "reference" / "reference.py")
gated_deltanet_chunk_scan_reference = _REF_MOD.gated_deltanet_chunk_scan_reference
gated_deltanet_chunk_scan_strong_numpy = _REF_MOD.gated_deltanet_chunk_scan_strong_numpy


def _make_random_inputs(seed: int, b: int, h: int, l: int, d: int):  # noqa: E741
    rng = np.random.default_rng(seed)
    inv_sqrt_d = 1.0 / np.sqrt(float(d))
    q = (rng.standard_normal((b, h, l, d)) * inv_sqrt_d).astype(np.float32)
    k = (rng.standard_normal((b, h, l, d)) * inv_sqrt_d).astype(np.float32)
    v = rng.uniform(-1.5, 1.5, size=(b, h, l, d)).astype(np.float32)
    alpha = rng.uniform(0.75, 1.0, size=(b, h, l)).astype(np.float32)
    beta = rng.uniform(0.0, 1.8, size=(b, h, l)).astype(np.float32)
    init_state = (rng.standard_normal((b, h, d, d)) * 0.1).astype(np.float32)
    return [q, k, v, alpha, beta, init_state]


def test_exact_associative_recall_and_householder_erasure():
    """Verify exact 1-step Delta overwrite (beta=1) and Householder reflection (beta=2)."""
    d = 8
    k0 = np.zeros((1, 1, 2, d), dtype=np.float32)
    k0[0, 0, :, 0] = 1.0
    q0 = k0.copy()
    v0 = np.zeros((1, 1, 2, d), dtype=np.float32)
    v0[0, 0, 0] = np.arange(1, d + 1, dtype=np.float32)
    v0[0, 0, 1] = -3.0 * np.ones(d, dtype=np.float32)
    alpha = np.ones((1, 1, 2), dtype=np.float32)
    beta = np.ones((1, 1, 2), dtype=np.float32)
    init_state = np.eye(d, dtype=np.float32).reshape(1, 1, d, d) * 5.0

    out, final_s = gated_deltanet_chunk_scan_reference(
        q0, k0, v0, alpha, beta, init_state
    )
    np.testing.assert_allclose(out[0, 0, 0], v0[0, 0, 0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out[0, 0, 1], v0[0, 0, 1], rtol=1e-6, atol=1e-6)

    beta_hh = np.full((1, 1, 1), 2.0, dtype=np.float32)
    zero_v = np.zeros((1, 1, 1, d), dtype=np.float32)
    out_hh, _ = gated_deltanet_chunk_scan_reference(
        q0[:, :, :1], k0[:, :, :1], zero_v, alpha[:, :, :1], beta_hh, final_s
    )
    np.testing.assert_allclose(out_hh[0, 0, 0], -v0[0, 0, 1], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "b,h,l,d",
    [(1, 1, 1, 8), (2, 3, 31, 16), (2, 2, 32, 24), (3, 2, 33, 40), (2, 4, 65, 64)],
)
def test_key_transposed_vector_layout_matches_reference(b: int, h: int, l: int, d: int):  # noqa: E741
    inputs = _make_random_inputs(100 + b * 13 + h * 7 + l + d, b, h, l, d)
    ref_out, ref_state = gated_deltanet_chunk_scan_reference(*inputs)
    vec_out, vec_state = gated_deltanet_chunk_scan_strong_numpy(*inputs)
    np.testing.assert_allclose(vec_out, ref_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vec_state, ref_state, rtol=1e-5, atol=1e-5)


def test_chunk_continuation_and_head_independence():
    """Splitting sequence [0:L] at tile boundary L1=32 equals full scan."""
    q, k, v, alpha, beta, s0 = _make_random_inputs(42, b=2, h=3, l=70, d=16)
    full_out, full_state = gated_deltanet_chunk_scan_reference(q, k, v, alpha, beta, s0)

    out_1, state_1 = gated_deltanet_chunk_scan_reference(
        q[:, :, :32], k[:, :, :32], v[:, :, :32], alpha[:, :, :32], beta[:, :, :32], s0
    )
    out_2, state_2 = gated_deltanet_chunk_scan_reference(
        q[:, :, 32:], k[:, :, 32:], v[:, :, 32:],
        alpha[:, :, 32:], beta[:, :, 32:], state_1,
    )
    np.testing.assert_allclose(full_out[:, :, :32], out_1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(full_out[:, :, 32:], out_2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(full_state, state_2, rtol=1e-5, atol=1e-5)

    single_out, single_s = gated_deltanet_chunk_scan_reference(
        q[1:2, 2:3], k[1:2, 2:3], v[1:2, 2:3],
        alpha[1:2, 2:3], beta[1:2, 2:3], s0[1:2, 2:3],
    )
    np.testing.assert_allclose(full_out[1:2, 2:3], single_out, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(full_state[1:2, 2:3], single_s, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "bad_case",
    ["bad_d_align", "bad_d_max", "bad_alpha_zero", "bad_beta_high", "bad_nan"],
)
def test_rejects_invalid_arguments(bad_case: str):
    q, k, v, alpha, beta, s0 = _make_random_inputs(9, b=1, h=1, l=4, d=16)
    if bad_case == "bad_d_align":
        q, k, v = q[..., :12], k[..., :12], v[..., :12]
        s0 = s0[..., :12, :12]
    elif bad_case == "bad_d_max":
        q = np.ones((1, 1, 4, 72), dtype=np.float32)
        k, v = q.copy(), q.copy()
        s0 = np.zeros((1, 1, 72, 72), dtype=np.float32)
    elif bad_case == "bad_alpha_zero":
        alpha[0, 0, 1] = 0.0
    elif bad_case == "bad_beta_high":
        beta[0, 0, 0] = 2.5
    else:
        q[0, 0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        gated_deltanet_chunk_scan_reference(q, k, v, alpha, beta, s0)
