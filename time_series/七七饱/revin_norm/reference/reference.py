# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Standalone NumPy reference for RevINNorm."""

from __future__ import annotations

import warnings

import numpy as np

MAX_BATCH = 8192
MAX_LENGTH = 4096
MAX_CHANNELS = 64
MAX_ELEMENTS = 1 << 28


def _validate_shape(x: np.ndarray) -> int:
    if x.ndim != 3 or x.dtype != np.float32:
        raise ValueError("x must be a 3-D float32 array with shape [B, L, C]")
    batch, length, channels = x.shape
    if batch <= 0 or batch > MAX_BATCH:
        raise ValueError(f"Invalid batch size: {batch}")
    if length < 1 or length > MAX_LENGTH:
        raise ValueError(f"Invalid sequence length: {length}")
    if channels <= 0 or channels > MAX_CHANNELS:
        raise ValueError(f"Invalid channels: {channels}")
    if batch * length * channels > MAX_ELEMENTS:
        raise ValueError("Input exceeds 2^28 elements limit")
    return channels


def _validate_affine(
    channels: int,
    affine: bool,
    gamma: np.ndarray | None,
    beta: np.ndarray | None,
) -> None:
    if not affine:
        return
    if gamma is None or beta is None:
        raise ValueError("gamma and beta are required when affine=True")
    if np.asarray(gamma).shape != (channels,) or np.asarray(beta).shape != (channels,):
        raise ValueError("gamma and beta must have shape [C]")


def revin_norm_ref(
    x: np.ndarray,
    eps: float = 1e-5,
    affine: bool = False,
    gamma: np.ndarray | None = None,
    beta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Reversible Instance Normalization along the time axis L."""
    arr = np.asarray(x)
    channels = _validate_shape(arr)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError(f"Invalid eps: {eps}")
    _validate_affine(channels, affine, gamma, beta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(arr, axis=1, keepdims=True)
        std = np.sqrt(np.nanmean((arr - mean) ** 2, axis=1, keepdims=True))
    y = (arr - mean) / (std + np.float32(eps))
    zero_mask = np.broadcast_to(std == 0.0, y.shape) & ~np.isnan(arr)
    y = np.where(zero_mask, np.float32(0.0), y)
    if affine:
        y = y * np.asarray(gamma, dtype=np.float32) + np.asarray(beta, dtype=np.float32)
    return (
        np.ascontiguousarray(y, dtype=np.float32),
        np.ascontiguousarray(mean[:, 0, :], dtype=np.float32),
        np.ascontiguousarray(std[:, 0, :], dtype=np.float32),
    )
