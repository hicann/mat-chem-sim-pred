# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference implementation for Fft3dBatchComplex."""

from __future__ import annotations

import numpy as np

MAX_BATCH = 16
MAX_AXIS_LEN = 512
MAX_VOL = 512 * 512 * 512
MAX_BYTES = 4 * 1024 * 1024 * 1024


def _validate_fft_args(arr: np.ndarray, norm_mode: int, axes_mask: int) -> None:
    if arr.ndim != 5 or arr.shape[-1] != 2:
        raise ValueError("x must have shape [B, Nx, Ny, Nz, 2]")
    batch, nx, ny, nz, _ = arr.shape
    if batch < 1 or batch > MAX_BATCH:
        raise ValueError(f"batch out of range: {batch}")
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError("spatial dimensions must be positive")
    if nx > MAX_AXIS_LEN or ny > MAX_AXIS_LEN or nz > MAX_AXIS_LEN:
        raise ValueError("axis length exceeds 512")
    if nx * ny * nz > MAX_VOL or batch * nx * ny * nz * 8 > MAX_BYTES:
        raise ValueError("volume exceeds size limit")
    if norm_mode not in (0, 1):
        raise ValueError(f"unsupported norm_mode={norm_mode}")
    if axes_mask < 1 or axes_mask > 7:
        raise ValueError(f"invalid axes_mask={axes_mask}")


def fft3d_batch_complex_reference(
    x: np.ndarray,
    inverse: bool = False,
    norm_mode: int = 0,
    axes_mask: int = 7,
) -> np.ndarray:
    """Compute out-of-place 3D batched complex DFT along selected axes."""
    arr = np.asarray(x, dtype=np.float32)
    _validate_fft_args(arr, norm_mode, axes_mask)
    axes = tuple(idx + 1 for idx in range(3) if (axes_mask & (1 << idx)) != 0)
    xc = arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)
    nm = "ortho" if norm_mode == 1 else "backward"
    yc = np.fft.ifftn(xc, axes=axes, norm=nm) if inverse else np.fft.fftn(xc, axes=axes, norm=nm)
    return np.stack([yc.real, yc.imag], axis=-1).astype(np.float32)
