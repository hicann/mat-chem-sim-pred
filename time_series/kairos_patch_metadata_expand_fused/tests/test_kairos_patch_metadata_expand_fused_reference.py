# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for KairosPatchMetadataExpandFused NumPy golden reference."""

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
    "kairos_patch_metadata_expand_fused_ref", ROOT / "reference" / "reference.py"
)
kairos_patch_metadata_expand_fused_reference = (
    _ref_mod.kairos_patch_metadata_expand_fused_reference
)
kairos_patch_metadata_expand_fused_strong = (
    _ref_mod.kairos_patch_metadata_expand_fused_strong
)
_evidence_mod = _load_module(
    "kairos_patch_metadata_expand_fused_evidence", ROOT / "benchmark_evidence.py"
)


def test_deterministic_two_level_kairos_metadata_expansion():
    """Category 1 (Deterministic): exact parent, position interval, routing, and -1 tail pad."""
    parent = np.array([[0, 1], [0, 1]], dtype=np.int64)
    pos = np.array([[[0, 128], [0, 128]], [[0, 128], [0, 128]]], dtype=np.int64)
    routing = np.array([[2, 0], [1, 2]], dtype=np.int64)
    divide = np.array([[1, 0], [1, 1]], dtype=np.uint8)

    out_par, out_pos, out_rout = kairos_patch_metadata_expand_fused_reference(
        parent, pos, routing, divide, output_patches=4
    )
    np.testing.assert_array_equal(
        out_par, np.array([[0, 0, 1, -1], [0, 0, 1, 1]], dtype=np.int64)
    )
    np.testing.assert_array_equal(
        out_rout, np.array([[2, 2, 0, -1], [1, 1, 2, 2]], dtype=np.int64)
    )
    expected_pos_b0 = np.array([[0, 64], [64, 128], [0, 128], [0, 0]], dtype=np.int64)
    expected_pos_b1 = np.array([[0, 64], [64, 128], [0, 64], [64, 128]], dtype=np.int64)
    np.testing.assert_array_equal(out_pos[0], expected_pos_b0)
    np.testing.assert_array_equal(out_pos[1], expected_pos_b1)


@pytest.mark.parametrize(
    "batch,patches",
    [(4, 4), (16, 8), (32, 16), (7, 13)],
)
def test_random_heterogeneous_splits_match_strong_bitwise(batch, patches):
    """Category 2 (Random): multi-scale heterogeneous splits match strong baseline bitwise."""
    rng = np.random.default_rng(20260727 + batch + patches)
    parent = rng.integers(0, patches, size=(batch, patches), dtype=np.int64)
    starts = rng.integers(0, 64, size=(batch, patches), dtype=np.int64)
    lengths = rng.integers(1, 65, size=(batch, patches), dtype=np.int64)
    pos = np.stack((starts, starts + lengths), axis=-1)
    routing = rng.integers(0, 3, size=(batch, patches), dtype=np.int64)
    divide = (rng.uniform(size=(batch, patches)) > 0.4).astype(np.uint8)
    out_p = min(2 * patches, patches + int(np.max(np.sum(divide, axis=1))) + 1)

    ref_outs = kairos_patch_metadata_expand_fused_reference(
        parent, pos, routing, divide, output_patches=out_p
    )
    str_outs = kairos_patch_metadata_expand_fused_strong(
        parent, pos, routing, divide, output_patches=out_p
    )
    for r_t, s_t in zip(ref_outs, str_outs):
        np.testing.assert_array_equal(r_t, s_t)


def test_boundary_zero_stride_expanded_parent_mapping():
    """Category 3 (Boundary): zero-stride broadcasted parent_mapping (Kairos bug regression)."""
    batch, patches = 8, 5
    parent_view = np.broadcast_to(np.arange(patches, dtype=np.int64)[None, :], (batch, patches))
    assert parent_view.strides[0] == 0
    pos = np.zeros((batch, patches, 2), dtype=np.int64)
    pos[:, :, 1] = 128
    routing = np.arange(batch * patches, dtype=np.int64).reshape(batch, patches) % 3
    divide = (routing > 0).astype(np.uint8)

    ref_view = kairos_patch_metadata_expand_fused_reference(parent_view, pos, routing, divide)
    ref_dense = kairos_patch_metadata_expand_fused_reference(
        parent_view.copy(), pos, routing, divide
    )
    str_view = kairos_patch_metadata_expand_fused_strong(parent_view, pos, routing, divide)
    for rv, rd, sv in zip(ref_view, ref_dense, str_view):
        np.testing.assert_array_equal(rv, rd)
        np.testing.assert_array_equal(rv, sv)


def test_boundary_odd_negative_large_midpoints_and_no_split():
    """Category 3 (Boundary): odd, negative, INT64-large intervals and all-zero divide."""
    big = (1 << 60) + 3
    parent = np.array([[5, 9]], dtype=np.int64)
    pos = np.array([[[-5, 2], [big, big + 5]]], dtype=np.int64)
    routing = np.array([[1, 2]], dtype=np.int64)
    divide_all = np.array([[1, 1]], dtype=np.uint8)

    ref_outs = kairos_patch_metadata_expand_fused_reference(parent, pos, routing, divide_all)
    str_outs = kairos_patch_metadata_expand_fused_strong(parent, pos, routing, divide_all)
    for r_t, s_t in zip(ref_outs, str_outs):
        np.testing.assert_array_equal(r_t, s_t)
    assert ref_outs[1][0, 0, 1] == -2
    assert ref_outs[1][0, 2, 1] == big + 2

    divide_none = np.zeros((1, 2), dtype=np.uint8)
    par0, pos0, rout0 = kairos_patch_metadata_expand_fused_reference(
        parent, pos, routing, divide_none
    )
    np.testing.assert_array_equal(par0, parent)
    np.testing.assert_array_equal(pos0, pos)
    np.testing.assert_array_equal(rout0, routing)


@pytest.mark.parametrize(
    "bad_case",
    [
        "bad_parent_ndim",
        "bad_routing_shape",
        "bad_pos_shape",
        "bad_dtype",
        "bad_out_too_small",
        "bad_out_too_large",
    ],
)
def test_invalid_arguments_rejected(bad_case):
    """Category 4 (Invalid-arg): invalid shapes, float dtypes, or output_patches fail."""
    parent = np.zeros((2, 4), dtype=np.int64)
    pos = np.zeros((2, 4, 2), dtype=np.int64)
    routing = np.zeros((2, 4), dtype=np.int64)
    divide = np.ones((2, 4), dtype=np.uint8)
    out_p = 8

    if bad_case == "bad_parent_ndim":
        parent, routing = parent[0], routing[0]
    elif bad_case == "bad_routing_shape":
        routing = np.zeros((2, 5), dtype=np.int64)
    elif bad_case == "bad_pos_shape":
        pos = np.zeros((2, 4, 3), dtype=np.int64)
    elif bad_case == "bad_dtype":
        parent = parent.astype(np.float32)
    elif bad_case == "bad_out_too_small":
        out_p = 7
    elif bad_case == "bad_out_too_large":
        out_p = 9

    with pytest.raises(ValueError):
        kairos_patch_metadata_expand_fused_reference(
            parent, pos, routing, divide, output_patches=out_p
        )


def test_benchmark_evidence_gate():
    """Category 4 (Invalid-arg): precision gate enforces 1e-5 bound."""
    assert _evidence_mod.precision_passed([0.0, 0.0, 0.0], 1e-5) is True
    assert _evidence_mod.precision_passed([1e-4], 1e-5) is False
