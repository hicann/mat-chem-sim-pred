#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for batched two-sided CUSUM alarm (matches Ascend C kernel semantics)."""

from __future__ import annotations

import numpy as np


def cusum_alarm_batch_fused(
    x: np.ndarray,
    mu: np.ndarray,
    drift_k: np.ndarray,
    threshold_h: np.ndarray,
    reset_on_alarm: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched two-sided CUSUM.

    Args:
        x: float32 [B, T]
        mu: float32 [B]
        drift_k: float32 [B]
        threshold_h: float32 [B]
        reset_on_alarm: if True, clear S+/S- after an alarm at time t (after writing outputs)

    Returns:
        s_pos, s_neg, alarms — each float32 [B, T]; alarms in {0.0, 1.0}
    """
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [B,T], got shape={x.shape}")
    b, t = x.shape
    mu = np.asarray(mu, dtype=np.float32).reshape(-1)
    drift_k = np.asarray(drift_k, dtype=np.float32).reshape(-1)
    threshold_h = np.asarray(threshold_h, dtype=np.float32).reshape(-1)
    if mu.shape != (b,) or drift_k.shape != (b,) or threshold_h.shape != (b,):
        raise ValueError("mu/drift_k/threshold_h must have shape [B]")

    x32 = np.asarray(x, dtype=np.float32)
    s_pos = np.zeros((b, t), dtype=np.float32)
    s_neg = np.zeros((b, t), dtype=np.float32)
    alarms = np.zeros((b, t), dtype=np.float32)

    for bi in range(b):
        cur_pos = 0.0
        cur_neg = 0.0
        k = float(drift_k[bi])
        h = float(threshold_h[bi])
        m = float(mu[bi])
        for ti in range(t):
            diff = float(x32[bi, ti]) - m
            cur_pos = cur_pos + diff - k
            cur_pos = max(cur_pos, 0.0)
            cur_neg = cur_neg - diff - k
            cur_neg = max(cur_neg, 0.0)
            alarm = 1.0 if (cur_pos > h or cur_neg > h) else 0.0
            s_pos[bi, ti] = cur_pos
            s_neg[bi, ti] = cur_neg
            alarms[bi, ti] = alarm
            if reset_on_alarm and alarm > 0.5:
                cur_pos = 0.0
                cur_neg = 0.0
    return s_pos, s_neg, alarms
