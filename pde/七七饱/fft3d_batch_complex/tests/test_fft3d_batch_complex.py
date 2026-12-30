# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for Fft3dBatchComplex NumPy reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF_PATH = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_SPEC = importlib.util.spec_from_file_location("fft3d_reference", _REF_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
fft3d_batch_complex_reference = _MOD.fft3d_batch_complex_reference


def test_impulse_backward_and_ortho_ratio() -> None:
    x = np.zeros((2, 4, 4, 4, 2), dtype=np.float32)
    x[:, 0, 0, 0, 0] = 1.0
    y_bwd = fft3d_batch_complex_reference(x, inverse=False, norm_mode=0, axes_mask=7)
    y_ort = fft3d_batch_complex_reference(x, inverse=False, norm_mode=1, axes_mask=7)
    np.testing.assert_allclose(y_bwd[..., 0], 1.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ort[..., 0], 0.125, rtol=1e-6, atol=1e-6)


def test_nonpow2_135_roundtrip_and_subset_axes() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 135, 1, 1, 2)).astype(np.float32)
    freq = fft3d_batch_complex_reference(x, inverse=False, norm_mode=1, axes_mask=7)
    rec = fft3d_batch_complex_reference(freq, inverse=True, norm_mode=1, axes_mask=7)
    rel = np.linalg.norm(rec - x) / np.linalg.norm(x)
    assert rel < 1e-5

    x_sub = rng.standard_normal((2, 4, 6, 8, 2)).astype(np.float32)
    y_sub = fft3d_batch_complex_reference(x_sub, inverse=False, norm_mode=1, axes_mask=3)
    assert y_sub.shape == x_sub.shape
    assert np.isclose(np.linalg.norm(y_sub), np.linalg.norm(x_sub), rtol=1e-5)


def test_rejects_bad_attrs() -> None:
    x = np.zeros((1, 4, 4, 4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="norm_mode"):
        fft3d_batch_complex_reference(x, norm_mode=2)
    with pytest.raises(ValueError, match="axes_mask"):
        fft3d_batch_complex_reference(x, axes_mask=0)
