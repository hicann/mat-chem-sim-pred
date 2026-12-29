# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
from reference import spherical_harmonics_ylm_ref


def test_axes_poles_and_xy_ordering():
    dirs = np.array(
        [[[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, -1.0]]]],
        dtype=np.float32,
    )
    y1 = spherical_harmonics_ylm_ref(dirs, lmax=1)
    np.testing.assert_allclose(y1[0, 0, 0], [0.2820948, 0.0, 0.4886025, 0.0], atol=1e-6)
    np.testing.assert_allclose(y1[0, 0, 1], [0.2820948, 0.0, 0.0, 0.4886025], atol=1e-6)
    np.testing.assert_allclose(y1[0, 0, 2], [0.2820948, 0.2931615, 0.0, 0.3908820], atol=1e-6)
    np.testing.assert_allclose(y1[0, 0, 3], [0.2820948, 0.0, -0.4886025, 0.0], atol=1e-6)


def test_sum_of_squares_and_gauss_legendre_orthogonality():
    lmax = 4
    z_nodes, z_weights = np.polynomial.legendre.leggauss(lmax + 1)
    n_phi = 2 * lmax + 1
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dirs = []
    weights = []
    for z_val, w_val in zip(z_nodes, z_weights):
        rho = np.sqrt(max(0.0, 1.0 - z_val * z_val))
        for phi in phis:
            dirs.append([rho * np.cos(phi), rho * np.sin(phi), z_val])
            weights.append(w_val * (2.0 * np.pi / n_phi))
    dir_arr = np.asarray(dirs, dtype=np.float32).reshape(1, len(dirs), 1, 3)
    w_arr = np.asarray(weights, dtype=np.float64)
    y = spherical_harmonics_ylm_ref(dir_arr, lmax=lmax)[0, :, 0, :].astype(np.float64)

    for l_deg in range(lmax + 1):
        start = l_deg * l_deg
        stop = (l_deg + 1) * (l_deg + 1)
        sq_sum = np.sum(y[:, start:stop] ** 2, axis=-1)
        np.testing.assert_allclose(sq_sum, (2 * l_deg + 1) / (4.0 * np.pi), rtol=1e-5)

    gram = (y * w_arr[:, None]).T @ y
    np.testing.assert_allclose(gram, np.eye((lmax + 1) ** 2), atol=1e-5)


def test_invalid_inputs_rejected():
    d = np.array([[[[0.0, 0.0, 1.0]]]], dtype=np.float32)
    with pytest.raises(ValueError, match="lmax"):
        spherical_harmonics_ylm_ref(d, lmax=5)
    with pytest.raises(ValueError, match="direction"):
        spherical_harmonics_ylm_ref(np.zeros((1, 2, 3), dtype=np.float32), lmax=1)
