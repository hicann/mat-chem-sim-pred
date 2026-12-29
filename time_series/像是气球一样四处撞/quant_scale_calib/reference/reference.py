# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for QuantScaleCalib."""

from __future__ import annotations

import numpy as np


def _validate_quant_attrs(
    mode: int,
    qmin: int,
    qmax: int,
    percentile: float,
    rows: int,
) -> None:
    if mode not in (0, 1, 2, 3):
        raise ValueError(f"invalid mode={mode}, expected 0..3")
    if qmin < -128 or qmax > 127:
        raise ValueError(f"quant bounds out of int8 range: [{qmin}, {qmax}]")
    if qmin >= qmax or qmax < 1:
        raise ValueError(f"invalid quant bounds [{qmin}, {qmax}]")
    if mode == 2:
        if not np.isfinite(percentile) or percentile < 50.0 or percentile >= 100.0:
            raise ValueError(f"invalid percentile={percentile}")
        if rows > (1 << 22):
            raise ValueError(f"mode 2 rows={rows} exceeds 2^22")


def _validate_calib_inputs(
    x: np.ndarray,
    mode: int,
    qmin: int,
    qmax: int,
    percentile: float,
) -> tuple[int, int]:
    if x.ndim < 1 or x.dtype != np.float32:
        raise ValueError(f"x must be >=1D float32, got {x.shape} {x.dtype}")
    cols = int(x.shape[-1])
    total = int(x.size)
    if cols < 1 or cols > 8192:
        raise ValueError(f"channel dim out of bounds: {cols}")
    if total < 1 or total > (1 << 26):
        raise ValueError(f"x total elements out of bounds: {total}")
    rows = total // cols
    _validate_quant_attrs(mode, qmin, qmax, percentile, rows)
    return rows, cols


def _calibrate_channel(
    v: np.ndarray,
    mode: int,
    qmin: int,
    qmax: int,
    percentile: float,
) -> tuple[np.float32, np.int32]:
    lo, hi = float(np.min(v)), float(np.max(v))
    if mode == 1:
        span = float(qmax - qmin)
        if lo > 0.0:
            s, z = hi / span, qmin
        elif hi < 0.0:
            s, z = abs(lo) / span, qmax
        else:
            s = (hi - lo) / span
            z = int(np.round(qmin - lo / s)) if s > 0.0 else qmin
        s = s if s > 0.0 else 1.0
        return np.float32(s), np.int32(min(max(z, qmin), qmax))

    if mode == 2:
        p_lo = float(np.percentile(v, 100.0 - percentile))
        p_hi = float(np.percentile(v, percentile))
        radius = max(abs(p_lo), abs(p_hi))
    else:
        radius = max(abs(lo), abs(hi))
    s = radius / float(qmax) if radius > 0.0 else 1.0
    if mode == 3 and radius > 0.0:
        s = float(np.exp2(np.round(np.log2(s))))
        while s * qmax < radius:
            s *= 2.0
    return np.float32(s), np.int32(0)


def quant_scale_calib_ref(
    x: np.ndarray,
    mode: int = 0,
    qmin: int = -128,
    qmax: int = 127,
    percentile: float = 99.99,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate per-channel scale/zp and quantize x[..., C] into int8."""
    _, cols = _validate_calib_inputs(x, mode, qmin, qmax, percentile)
    flat = x.reshape(-1, cols)
    scale = np.ones(cols, dtype=np.float32)
    zp = np.zeros(cols, dtype=np.int32)
    q = np.zeros(x.shape, dtype=np.int8)

    for c in range(cols):
        col = flat[:, c]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            continue
        sc, zv = _calibrate_channel(valid, mode, qmin, qmax, percentile)
        scale[c] = sc
        zp[c] = zv
        ratio = x[..., c] / sc
        code = np.clip(np.round(ratio) + int(zv), qmin, qmax)
        q[..., c] = np.nan_to_num(code, nan=0.0).astype(np.int8)
    return scale, zp, q
