#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Correctness tests for CusumAlarmBatchFused CPU reference (no NPU required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_spec = importlib.util.spec_from_file_location("cusum_cpu_reference", _REF)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
cusum_alarm_batch_fused = _mod.cusum_alarm_batch_fused


def _manual_one_channel(x, mu, k, h, reset):
    s_pos = np.zeros_like(x)
    s_neg = np.zeros_like(x)
    alarms = np.zeros_like(x)
    cur_pos = 0.0
    cur_neg = 0.0
    for t in range(x.shape[0]):
        diff = float(x[t]) - mu
        cur_pos = max(0.0, cur_pos + diff - k)
        cur_neg = max(0.0, cur_neg - diff - k)
        alarm = 1.0 if (cur_pos > h or cur_neg > h) else 0.0
        s_pos[t] = cur_pos
        s_neg[t] = cur_neg
        alarms[t] = alarm
        if reset and alarm > 0.5:
            cur_pos = 0.0
            cur_neg = 0.0
    return s_pos, s_neg, alarms


def test_deterministic_small_no_reset():
    x = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
    mu = np.array([0.0], dtype=np.float32)
    k = np.array([0.5], dtype=np.float32)
    h = np.array([10.0], dtype=np.float32)  # high threshold: no alarm
    sp, sn, al = cusum_alarm_batch_fused(x, mu, k, h, reset_on_alarm=False)
    exp_sp, exp_sn, exp_al = _manual_one_channel(x[0], 0.0, 0.5, 10.0, False)
    assert np.array_equal(sp[0], exp_sp)
    assert np.array_equal(sn[0], exp_sn)
    assert np.array_equal(al[0], exp_al)
    assert al.sum() == 0.0


def test_alarm_and_reset():
    # Push positive CUSUM over threshold quickly
    x = np.array([[5.0, 5.0, 5.0, 0.0]], dtype=np.float32)
    mu = np.array([0.0], dtype=np.float32)
    k = np.array([0.0], dtype=np.float32)
    h = np.array([4.0], dtype=np.float32)
    sp, _sn, al = cusum_alarm_batch_fused(x, mu, k, h, reset_on_alarm=True)
    assert al[0, 0] == 1.0
    # After reset, next step starts from 0 then adds 5
    assert sp[0, 0] == 5.0
    assert sp[0, 1] == 5.0
    assert al[0, 1] == 1.0


def test_batch_random_matches_manual():
    rng = np.random.default_rng(42)
    b, t = 4, 32
    x = rng.standard_normal((b, t), dtype=np.float32)
    mu = rng.standard_normal((b,), dtype=np.float32) * 0.1
    k = np.abs(rng.standard_normal((b,), dtype=np.float32)) * 0.05 + 0.01
    h = np.abs(rng.standard_normal((b,), dtype=np.float32)) + 0.5
    for reset in (True, False):
        sp, sn, al = cusum_alarm_batch_fused(x, mu, k, h, reset_on_alarm=reset)
        for bi in range(b):
            e_sp, e_sn, e_al = _manual_one_channel(
                x[bi], float(mu[bi]), float(k[bi]), float(h[bi]), reset
            )
            assert np.allclose(sp[bi], e_sp, rtol=0, atol=0)
            assert np.allclose(sn[bi], e_sn, rtol=0, atol=0)
            assert np.array_equal(al[bi], e_al)


def test_rejects_bad_rank():
    with pytest.raises(ValueError):
        cusum_alarm_batch_fused(
            np.zeros((2,), dtype=np.float32), np.zeros(2), np.zeros(2), np.zeros(2)
        )
