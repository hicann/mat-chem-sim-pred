# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for HierarchicalForecastMintReconcileFused reference semantics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_OP_ROOT = str(Path(__file__).resolve().parents[1])
if _OP_ROOT not in sys.path:
    sys.path.insert(0, _OP_ROOT)

from reference.reference import hierarchical_forecast_mint_reconcile_reference


def test_exact_coherency_and_nonnegativity():
    sum_mat = np.vstack([np.ones((1, 4), dtype=np.float32), np.eye(4, dtype=np.float32)])
    y_hat = np.array([[10.0, 4.0, 3.0, 2.0, -1.0], [5.0, 2.0, 1.0, 1.0, 2.0]], dtype=np.float32)
    w_inv = np.ones_like(y_hat)
    y_rec, b_bot, loss = hierarchical_forecast_mint_reconcile_reference(y_hat, w_inv, sum_mat, pg_iters=20)
    assert np.all(b_bot >= -1e-7)
    assert np.allclose(y_rec, b_bot @ sum_mat.T, atol=1e-6)
    assert np.allclose(y_rec[:, 0], np.sum(b_bot, axis=-1), atol=1e-6)
    assert np.all(loss >= 0.0)


def test_already_coherent_input_has_zero_loss():
    sum_mat = np.vstack([np.ones((1, 3), dtype=np.float32), np.eye(3, dtype=np.float32)])
    b_true = np.array([[1.2, 2.4, 3.6]], dtype=np.float32)
    y_hat = b_true @ sum_mat.T
    y_rec, b_bot, loss = hierarchical_forecast_mint_reconcile_reference(
        y_hat, np.ones_like(y_hat), sum_mat, pg_iters=8
    )
    assert np.allclose(b_bot, b_true, atol=1e-5)
    assert np.allclose(y_rec, y_hat, atol=1e-5)
    assert np.allclose(loss, 0.0, atol=1e-6)


def test_invalid_shapes_raise():
    with pytest.raises(ValueError):
        hierarchical_forecast_mint_reconcile_reference(
            np.ones((4, 5), dtype=np.float32),
            np.ones((4, 5), dtype=np.float32),
            np.ones((4, 3), dtype=np.float32),
        )
