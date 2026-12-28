# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for Fft3dBatchComplex."""

import numpy as np
import pytest


def fft3d_batch_complex_ref(x: np.ndarray, inverse: bool = False, norm: str = "backward", axes=(1, 2, 3)) -> np.ndarray:
    if x.ndim != 5 or x.shape[-1] != 2:
        raise ValueError(f"x must have shape [B, Nx, Ny, Nz, 2], got {x.shape}")
    if norm not in ("backward", "forward", "ortho"):
        raise ValueError(f"unsupported norm={norm}")
    z = x[..., 0].astype(np.float64) + 1j * x[..., 1].astype(np.float64)
    fn = np.fft.ifftn if inverse else np.fft.fftn
    y = fn(z, axes=axes, norm=norm)
    return np.stack([y.real, y.imag], axis=-1).astype(np.float32)


def test_parseval_and_roundtrip():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 4, 6, 8, 2)).astype(np.float32)
    y = fft3d_batch_complex_ref(x, inverse=False, norm="ortho", axes=(1, 2, 3))
    np.testing.assert_allclose(np.sum(x.astype(np.float64) ** 2), np.sum(y.astype(np.float64) ** 2), rtol=1e-5)
    x_rec = fft3d_batch_complex_ref(y, inverse=True, norm="ortho", axes=(1, 2, 3))
    np.testing.assert_allclose(x_rec, x, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("shape", "inv", "norm", "axes"), [
    ((1, 4, 1, 1, 2), False, "backward", (1, 2, 3)),
    ((2, 8, 8, 8, 2), False, "forward", (1, 2, 3)),
    ((2, 5, 6, 7, 2), True, "backward", (1, 3)),
])
def test_shapes_and_axes(shape, inv, norm, axes):
    rng = np.random.default_rng(sum(shape))
    x = rng.standard_normal(shape).astype(np.float32)
    y = fft3d_batch_complex_ref(x, inverse=inv, norm=norm, axes=axes)
    assert y.shape == shape and y.dtype == np.float32 and np.isfinite(y).all()


def test_invalid():
    with pytest.raises(ValueError):
        fft3d_batch_complex_ref(np.zeros((1, 4, 4, 4, 3), dtype=np.float32))
