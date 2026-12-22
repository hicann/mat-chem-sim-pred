# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for KairosDynamicPatchSplitFused NumPy golden reference."""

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
    "kairos_dynamic_patch_split_fused_ref", ROOT / "reference" / "reference.py"
)
kairos_dynamic_patch_split_fused_reference = (
    _ref_mod.kairos_dynamic_patch_split_fused_reference
)
kairos_dynamic_patch_split_fused_strong = _ref_mod.kairos_dynamic_patch_split_fused_strong
_evidence_mod = _load_module(
    "kairos_dynamic_patch_split_fused_evidence", ROOT / "benchmark_evidence.py"
)


def test_deterministic_split_and_undivided_packing():
    """Category 1 (Deterministic): exact split of patch 0, passthrough of patch 1."""
    x = np.arange(1, 17, dtype=np.float32).reshape(1, 2, 8)
    mask = np.ones_like(x)
    size = np.array([[6, 8]], dtype=np.int64)
    weights = np.array([[[0.2, 0.8], [0.6, 0.4]]], dtype=np.float32)
    indices = np.array([[[1, 3], [0, 2]]], dtype=np.int64)
    to_divide = np.array([[1, 0]], dtype=np.uint8)

    xo, mo, so, wo, io = kairos_dynamic_patch_split_fused_reference(
        x, mask, size, weights, indices, to_divide, output_patches=3
    )
    np.testing.assert_array_equal(so, np.array([[3, 3, 8]], dtype=np.int64))
    np.testing.assert_array_equal(xo[0, 0], np.array([1, 2, 3, 0, 0, 0, 0, 0], dtype=np.float32))
    np.testing.assert_array_equal(xo[0, 1], np.array([4, 5, 6, 0, 0, 0, 0, 0], dtype=np.float32))
    np.testing.assert_array_equal(xo[0, 2], x[0, 1])
    np.testing.assert_array_equal(mo[0, 0], np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float32))
    np.testing.assert_array_equal(wo[0, :2], np.repeat(weights[0, :1], 2, axis=0))
    np.testing.assert_array_equal(io[0, :2], np.repeat(indices[0, :1], 2, axis=0))


@pytest.mark.parametrize(
    "batch,patches,patch_size,experts",
    [
        (4, 4, 128, 3),
        (16, 8, 128, 3),
        (8, 12, 64, 4),
        (5, 7, 32, 2),
    ],
)
def test_random_heterogeneous_divide_matches_strong_bitwise(
    batch, patches, patch_size, experts
):
    """Category 2 (Random): heterogeneous per-batch splits & variable patch sizes match strong."""
    rng = np.random.default_rng(20260727 + batch + patches)
    x = rng.standard_normal((batch, patches, patch_size), dtype=np.float32)
    mask = (rng.uniform(size=(batch, patches, patch_size)) > 0.1).astype(np.float32)
    size = rng.integers(1, patch_size + 1, size=(batch, patches), dtype=np.int64)
    weights = rng.uniform(0.0, 1.0, size=(batch, patches, experts)).astype(np.float32)
    indices = rng.integers(0, 5, size=(batch, patches, experts), dtype=np.int64)
    to_divide = (rng.uniform(size=(batch, patches)) > 0.45).astype(np.uint8)
    out_p = patches + int(np.max(np.sum(to_divide, axis=1))) + 1
    out_p = min(out_p, 2 * patches)

    ref_outs = kairos_dynamic_patch_split_fused_reference(
        x, mask, size, weights, indices, to_divide, output_patches=out_p
    )
    str_outs = kairos_dynamic_patch_split_fused_strong(
        x, mask, size, weights, indices, to_divide, output_patches=out_p
    )
    for r_t, s_t in zip(ref_outs, str_outs):
        np.testing.assert_array_equal(r_t, s_t)


def test_boundary_nan_preservation_and_zero_or_full_splits():
    """Category 3 (Boundary): NaNs in masked context, odd sizes, all-zero and all-one divide."""
    x = np.ones((2, 2, 8), dtype=np.float32)
    x[0, 0, 1] = np.nan
    x[1, 1, 5] = np.nan
    mask = np.where(np.isnan(x), 0.0, 1.0).astype(np.float32)
    size = np.array([[5, 0], [8, 8]], dtype=np.int64)
    weights = np.ones((2, 2, 1), dtype=np.float32)
    indices = np.zeros((2, 2, 1), dtype=np.int64)
    to_divide = np.array([[1, 1], [0, 0]], dtype=np.uint8)

    ref_outs = kairos_dynamic_patch_split_fused_reference(
        x, mask, size, weights, indices, to_divide, output_patches=4
    )
    str_outs = kairos_dynamic_patch_split_fused_strong(
        x, mask, size, weights, indices, to_divide, output_patches=4
    )
    assert np.isnan(ref_outs[0][0, 0, 1])
    assert np.isnan(ref_outs[0][1, 1, 5])
    np.testing.assert_array_equal(ref_outs[2], np.array([[2, 3, 0, 0], [8, 8, 0, 0]], dtype=np.int64))
    for r_t, s_t in zip(ref_outs, str_outs):
        np.testing.assert_allclose(r_t, s_t, rtol=0.0, atol=0.0, equal_nan=True)


def test_boundary_broadcasted_to_divide_and_size():
    """Category 3 (Boundary): zero-stride broadcasted views produce exact results."""
    rng = np.random.default_rng(17)
    x = rng.standard_normal((3, 4, 16), dtype=np.float32)
    mask = np.ones_like(x)
    size = np.broadcast_to(np.array([[16, 8, 16, 8]], dtype=np.int64), (3, 4))
    weights = np.ones((3, 4, 3), dtype=np.float32)
    indices = np.zeros((3, 4, 3), dtype=np.int64)
    to_divide = np.broadcast_to(np.array([[1, 0, 1, 0]], dtype=np.uint8), (3, 4))

    ref_outs = kairos_dynamic_patch_split_fused_reference(
        x, mask, size, weights, indices, to_divide
    )
    assert ref_outs[0].shape == (3, 6, 16)


@pytest.mark.parametrize(
    "bad_case",
    [
        "bad_x_ndim",
        "bad_patch_align",
        "bad_experts",
        "bad_size_negative",
        "bad_size_overflow",
        "bad_out_patches_small",
        "bad_out_patches_large",
    ],
)
def test_invalid_arguments_rejected(bad_case):
    """Category 4 (Invalid-arg): invalid shapes, alignments, sizes, or output_patches fail."""
    x = np.ones((2, 4, 16), dtype=np.float32)
    mask = np.ones((2, 4, 16), dtype=np.float32)
    size = np.full((2, 4), 16, dtype=np.int64)
    weights = np.ones((2, 4, 3), dtype=np.float32)
    indices = np.zeros((2, 4, 3), dtype=np.int64)
    to_divide = np.ones((2, 4), dtype=np.uint8)
    out_p = 8

    if bad_case == "bad_x_ndim":
        x, mask = x[0], mask[0]
    elif bad_case == "bad_patch_align":
        x, mask = np.ones((2, 4, 12), dtype=np.float32), np.ones((2, 4, 12), dtype=np.float32)
    elif bad_case == "bad_experts":
        weights, indices = np.ones((2, 4, 9), dtype=np.float32), np.zeros((2, 4, 9), dtype=np.int64)
    elif bad_case == "bad_size_negative":
        size[0, 0] = -1
    elif bad_case == "bad_size_overflow":
        size[0, 0] = 32
    elif bad_case == "bad_out_patches_small":
        out_p = 6
    elif bad_case == "bad_out_patches_large":
        out_p = 9

    with pytest.raises(ValueError):
        kairos_dynamic_patch_split_fused_reference(
            x, mask, size, weights, indices, to_divide, output_patches=out_p
        )


def test_benchmark_evidence_gate():
    """Category 4 (Invalid-arg): precision helper validates finite differences."""
    assert _evidence_mod.precision_passed([0.0, 0.0, 0.0, 0.0, 0.0], 1e-5) is True
    assert _evidence_mod.precision_passed([float("inf")], 1e-5) is False
