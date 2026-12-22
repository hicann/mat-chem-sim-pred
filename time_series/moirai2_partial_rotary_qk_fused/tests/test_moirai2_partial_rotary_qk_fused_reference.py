# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for Moirai2PartialRotaryQkFused NumPy golden reference."""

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


_ref_mod = _load_module(
    "moirai2_partial_rotary_qk_fused_ref", ROOT / "reference" / "reference.py"
)
moirai2_partial_rotary_qk_fused_reference = (
    _ref_mod.moirai2_partial_rotary_qk_fused_reference
)
moirai2_partial_rotary_qk_fused_strong = _ref_mod.moirai2_partial_rotary_qk_fused_strong
_evidence_mod = _load_module(
    "moirai2_partial_rotary_qk_fused_evidence", ROOT / "benchmark_evidence.py"
)


def _make_rope_tables(table_len: int, rotary_dim: int) -> tuple[np.ndarray, np.ndarray]:
    half = rotary_dim // 2
    theta = 1.0 / np.power(10000.0, np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim)
    angles = np.outer(np.arange(table_len, dtype=np.float32), theta)
    angles = np.repeat(angles, 2, axis=-1)
    assert angles.shape == (table_len, half * 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def test_deterministic_quarter_turn_and_tail_passthrough():
    """Category 1 (Deterministic): 90-degree rotation on R=8, exact passthrough on [8..16)."""
    query = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 1, 16)
    key = (-np.arange(1, 17, dtype=np.float32)).reshape(1, 1, 1, 16)
    cosine = np.zeros((4, 8), dtype=np.float32)
    sine = np.zeros((4, 8), dtype=np.float32)
    cosine[0] = 1.0
    sine[2] = 1.0
    seq_id = np.array([[2]], dtype=np.int64)

    q_out, k_out = moirai2_partial_rotary_qk_fused_reference(
        query, key, cosine, sine, seq_id
    )
    expected_q = np.array(
        [-2, 1, -4, 3, -6, 5, -8, 7, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.float32
    ).reshape(1, 1, 1, 16)
    expected_k = -expected_q
    np.testing.assert_array_equal(q_out, expected_q)
    np.testing.assert_array_equal(k_out, expected_k)


def test_deterministic_arbitrary_nonpaired_trig_entries():
    """Category 1 (Deterministic): distinct even/odd cosine and sine entries match formula."""
    query = np.zeros((1, 1, 1, 8), dtype=np.float32)
    key = np.zeros((1, 1, 1, 8), dtype=np.float32)
    query[0, 0, 0, :2] = [3.0, 4.0]
    key[0, 0, 0, :2] = [5.0, -2.0]
    cosine = np.ones((2, 8), dtype=np.float32)
    sine = np.zeros((2, 8), dtype=np.float32)
    cosine[1, :2] = [0.6, 0.8]
    sine[1, :2] = [0.5, 0.25]

    q_out, k_out = moirai2_partial_rotary_qk_fused_reference(
        query, key, cosine, sine, np.array([[1]], dtype=np.int64)
    )
    np.testing.assert_allclose(q_out[0, 0, 0, :2], [-0.2, 3.95], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(k_out[0, 0, 0, :2], [4.0, -0.35], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "shape,rotary_dim",
    [
        ((4, 6, 10, 64), 32),
        ((16, 6, 36, 64), 32),
        ((3, 4, 19, 48), 24),
        ((2, 8, 9, 128), 64),
    ],
)
def test_random_reference_matches_strong_and_preserves_norm(shape, rotary_dim):
    """Category 2 (Random): reference matches strong baseline and preserves rotary L2 norm."""
    rng = np.random.default_rng(20260725 + shape[0] + shape[2])
    query = rng.standard_normal(shape, dtype=np.float32)
    key = rng.standard_normal(shape, dtype=np.float32)
    cos_tbl, sin_tbl = _make_rope_tables(512, rotary_dim)
    seq_id = rng.integers(0, 512, size=(shape[0], shape[2]), dtype=np.int64)

    q_ref, k_ref = moirai2_partial_rotary_qk_fused_reference(
        query, key, cos_tbl, sin_tbl, seq_id
    )
    q_str, k_str = moirai2_partial_rotary_qk_fused_strong(
        query, key, cos_tbl, sin_tbl, seq_id
    )
    np.testing.assert_allclose(q_ref, q_str, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(k_ref, k_str, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(q_ref[..., rotary_dim:], query[..., rotary_dim:])
    np.testing.assert_allclose(
        np.linalg.norm(q_ref, axis=-1), np.linalg.norm(query, axis=-1), rtol=1e-5, atol=1e-5
    )


def test_random_batch_independence_and_broadcast_sequence_id():
    """Category 2 (Random): batch slices are independent and zero-stride sequence_id works."""
    rng = np.random.default_rng(99)
    query = rng.uniform(-2.0, 2.0, size=(5, 3, 12, 32)).astype(np.float32)
    key = rng.uniform(-2.0, 2.0, size=(5, 3, 12, 32)).astype(np.float32)
    cos_tbl, sin_tbl = _make_rope_tables(64, 16)
    seq_id = np.broadcast_to(np.arange(12, dtype=np.int64)[None, :], (5, 12))

    q_all, k_all = moirai2_partial_rotary_qk_fused_reference(
        query, key, cos_tbl, sin_tbl, seq_id
    )
    for b in range(5):
        q_b, k_b = moirai2_partial_rotary_qk_fused_reference(
            query[b:b + 1], key[b:b + 1], cos_tbl, sin_tbl, seq_id[b:b + 1]
        )
        np.testing.assert_array_equal(q_all[b:b + 1], q_b)
        np.testing.assert_array_equal(k_all[b:b + 1], k_b)


def test_boundary_full_rotary_and_minimal_shapes():
    """Category 3 (Boundary): R == D (no tail), B=1/H=1/L=1/D=8, and last table index T-1."""
    rng = np.random.default_rng(314)
    query = rng.standard_normal((1, 1, 1, 8), dtype=np.float32)
    key = rng.standard_normal((1, 1, 1, 8), dtype=np.float32)
    cos_tbl, sin_tbl = _make_rope_tables(1, 8)
    seq_id = np.array([[0]], dtype=np.int64)

    q_ref, k_ref = moirai2_partial_rotary_qk_fused_reference(
        query, key, cos_tbl, sin_tbl, seq_id
    )
    q_str, k_str = moirai2_partial_rotary_qk_fused_strong(
        query, key, cos_tbl, sin_tbl, seq_id
    )
    np.testing.assert_allclose(q_ref, query, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(k_ref, key, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(q_ref, q_str)
    np.testing.assert_array_equal(k_ref, k_str)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"q_shape": (2, 4, 16), "k_shape": (2, 4, 16)},
        {"q_shape": (2, 4, 6, 16), "k_shape": (2, 4, 6, 32)},
        {"q_shape": (2, 4, 6, 12), "k_shape": (2, 4, 6, 12)},
        {"t_shape": (32, 10)},
        {"t_shape": (32, 64)},
        {"seq_shape": (2, 5)},
        {"seq_val": -1},
        {"seq_val": 32},
    ],
)
def test_invalid_arguments_rejected(bad_kwargs):
    """Category 4 (Invalid-arg): malformed shapes, alignments, or out-of-range positions fail."""
    q_shape = bad_kwargs.get("q_shape", (2, 4, 6, 32))
    k_shape = bad_kwargs.get("k_shape", (2, 4, 6, 32))
    t_shape = bad_kwargs.get("t_shape", (32, 16))
    seq_shape = bad_kwargs.get("seq_shape", (2, 6))
    seq_val = bad_kwargs.get("seq_val", 0)

    query = np.ones(q_shape, dtype=np.float32)
    key = np.ones(k_shape, dtype=np.float32)
    cos_tbl = np.ones(t_shape, dtype=np.float32)
    sin_tbl = np.zeros(t_shape, dtype=np.float32)
    seq_id = np.full(seq_shape, seq_val, dtype=np.int64)
    with pytest.raises(ValueError):
        moirai2_partial_rotary_qk_fused_reference(query, key, cos_tbl, sin_tbl, seq_id)


def test_benchmark_evidence_gate():
    """Category 4 (Invalid-arg): precision gate rejects NaN/Inf and above-tolerance diffs."""
    assert _evidence_mod.precision_passed([0.0, 1e-6], 1e-5) is True
    assert _evidence_mod.precision_passed([2e-5], 1e-5) is False
    assert _evidence_mod.precision_passed([float("nan")], 1e-5) is False
    with pytest.raises(RuntimeError):
        _evidence_mod.require_precision_pass([], 1e-5)
