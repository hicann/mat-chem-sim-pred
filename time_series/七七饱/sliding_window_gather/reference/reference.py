# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for SlidingWindowGather."""

from __future__ import annotations

import numpy as np


def _validate_swg_inputs(
    x: np.ndarray,
    win: int,
    stride: int,
    dilation: int,
) -> tuple[int, int]:
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [N, C], got shape {x.shape}")
    if x.dtype != np.float32:
        raise ValueError(f"x dtype must be float32, got {x.dtype}")
    n, c = x.shape
    if n < 0 or n > (1 << 24):
        raise ValueError(f"x length out of bounds: {n}")
    if c < 1 or c > 256 or n * c > (1 << 28):
        raise ValueError(f"x shape out of bounds: ({n}, {c})")
    if win < 1 or win > 8192:
        raise ValueError(f"invalid win={win}")
    if stride < 1 or stride > 8192:
        raise ValueError(f"invalid stride={stride}")
    if dilation < 1 or dilation > 64:
        raise ValueError(f"invalid dilation={dilation}, must be in [1, 64]")
    return n, c


def sliding_window_gather_ref(
    x: np.ndarray,
    win: int = 1024,
    stride: int = 256,
    dilation: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strided dilated sliding windows and source indices from x[N, C]."""
    n, c = _validate_swg_inputs(x, win, stride, dilation)
    span = (win - 1) * dilation + 1
    p = (n - span) // stride + 1 if n >= span else 0
    if p > 1_000_000 or p * win * c > 50_000_000:
        raise ValueError(f"output size out of bounds: P={p}, win={win}, C={c}")

    if p == 0:
        return np.empty((0, win, c), dtype=np.float32), np.empty(
            (0, win), dtype=np.int32
        )

    idx = (
        np.arange(p, dtype=np.int64)[:, None] * stride
        + np.arange(win, dtype=np.int64)[None, :] * dilation
    )
    out = x[idx.reshape(-1), :].reshape(p, win, c)
    return out.astype(np.float32, copy=True), idx.astype(np.int32)
