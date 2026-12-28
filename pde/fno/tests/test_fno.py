#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import importlib.util
from pathlib import Path

import numpy as np
import pytest


_benchmark_spec = importlib.util.spec_from_file_location(
    "_fno_cpu_benchmark", Path(__file__).with_name("benchmark_fno.py")
)
_benchmark = importlib.util.module_from_spec(_benchmark_spec)
_benchmark_spec.loader.exec_module(_benchmark)

FNO_PI = _benchmark.FNO_PI
dft_1d = _benchmark.dft_1d
idft_1d = _benchmark.idft_1d


def fno_numpy(
    inputs,
    lift_weight,
    lift_bias,
    spectral_weight_real,
    spectral_weight_imag,
    project_weight,
    project_bias,
    grid_dim,
    modes,
):
    return _benchmark.fno_numpy(
        inputs,
        lift_weight,
        lift_bias,
        spectral_weight_real,
        spectral_weight_imag,
        project_weight,
        project_bias,
        inputs.shape[1],
        modes,
    )



class TestFNO:
    @staticmethod
    def test_dft_roundtrip():
        signal = np.random.randn(8).astype(np.float32)
        re, im = dft_1d(signal)
        recovered = idft_1d(re, im)
        assert np.allclose(signal, recovered, atol=1e-5)

    @staticmethod
    def test_fno_forward_small():
        np.random.seed(42)
        batch = 2
        grid = 8
        in_ch = 2
        hidden_ch = 4
        out_ch = 1
        modes = 4

        inputs = np.random.randn(batch, grid, in_ch).astype(np.float32)
        lift_w = np.random.randn(hidden_ch, in_ch).astype(np.float32)
        lift_b = np.random.randn(hidden_ch).astype(np.float32)
        spec_re = np.random.randn(hidden_ch, hidden_ch, modes).astype(np.float32)
        spec_im = np.random.randn(hidden_ch, hidden_ch, modes).astype(np.float32)
        proj_w = np.random.randn(out_ch, hidden_ch).astype(np.float32)
        proj_b = np.random.randn(out_ch).astype(np.float32)

        result = fno_numpy(
            inputs, lift_w, lift_b, spec_re, spec_im, proj_w, proj_b, grid, modes
        )
        assert result.shape == (batch, grid, out_ch)
        assert np.all(np.isfinite(result))

    @staticmethod
    def test_fno_zero_weights():
        np.random.seed(42)
        batch = 1
        grid = 8
        in_ch = 1
        hidden_ch = 2
        out_ch = 1
        modes = 2

        inputs = np.random.randn(batch, grid, in_ch).astype(np.float32)
        lift_w = np.zeros((hidden_ch, in_ch)).astype(np.float32)
        lift_b = np.zeros(hidden_ch).astype(np.float32)
        spec_re = np.zeros((hidden_ch, hidden_ch, modes)).astype(np.float32)
        spec_im = np.zeros((hidden_ch, hidden_ch, modes)).astype(np.float32)
        proj_w = np.zeros((out_ch, hidden_ch)).astype(np.float32)
        proj_b = np.zeros(out_ch).astype(np.float32)

        result = fno_numpy(
            inputs, lift_w, lift_b, spec_re, spec_im, proj_w, proj_b, grid, modes
        )
        assert np.allclose(result, 0, atol=1e-6)


# CPU FNO reference consistency regression cases.


def _fno_cpu_entry(entry):
    if entry == "reference":
        return fno_numpy
    import benchmark_fno

    return benchmark_fno.fno_numpy


def _constant_fno_output(entry, values, matrix, lift=None, project=None, biases=None):
    values = np.asarray(values, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    hidden = matrix.shape[0]
    if lift is None:
        lift = np.eye(hidden, dtype=np.float32)
    if project is None:
        project = np.eye(hidden, dtype=np.float32)
    if biases is None:
        biases = (
            np.zeros(hidden, dtype=np.float32),
            np.zeros(project.shape[0], dtype=np.float32),
        )
    inputs = np.broadcast_to(values, (2, 4, values.size)).copy()
    original = inputs.copy()
    real = matrix[:, :, None]
    result = _fno_cpu_entry(entry)(
        inputs, lift, biases[0], real, np.zeros_like(real), project, biases[1], 4, 1
    )
    np.testing.assert_array_equal(inputs, original)
    return result


def _assert_constant_fno_output(actual, values):
    expected = np.broadcast_to(
        np.asarray(values, dtype=np.float32), (2, 4, len(values))
    )
    assert actual.dtype == np.float32
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)


@pytest.mark.parametrize("entry", ["reference", "benchmark"])
def test_fno_cpu_identity_without_channel_mixing(entry):
    actual = _constant_fno_output(entry, [1.0, 2.0, -1.0], np.eye(3, dtype=np.float32))
    _assert_constant_fno_output(actual, [1.0, 2.0, -1.0])


@pytest.mark.parametrize("entry", ["reference", "benchmark"])
def test_fno_cpu_dc_channel_swap(entry):
    actual = _constant_fno_output(entry, [1.0, 2.0], [[0.0, 1.0], [1.0, 0.0]])
    _assert_constant_fno_output(actual, [2.0, 1.0])


@pytest.mark.parametrize("entry", ["reference", "benchmark"])
def test_fno_cpu_nonsymmetric_channel_matrix(entry):
    matrix = [[1.0, 2.0, 0.0], [-1.0, 0.0, 3.0], [2.0, -1.0, 1.0]]
    actual = _constant_fno_output(entry, [1.0, 2.0, -1.0], matrix)
    _assert_constant_fno_output(actual, [5.0, -4.0, -1.0])


@pytest.mark.parametrize("entry", ["reference", "benchmark"])
def test_fno_cpu_lift_and_projection_around_spectral_mixing(entry):
    lift = np.array([[1.0, 1.0], [2.0, -1.0], [0.5, 0.5]], dtype=np.float32)
    project = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, -1.0]], dtype=np.float32)
    biases = (
        np.array([0.5, -0.5, 1.0], dtype=np.float32),
        np.array([0.25, -0.75], dtype=np.float32),
    )
    matrix = [[1.0, 2.0, 0.0], [-1.0, 0.0, 3.0], [2.0, -1.0, 1.0]]
    actual = _constant_fno_output(entry, [1.0, 2.0], matrix, lift, project, biases)
    _assert_constant_fno_output(actual, [12.75, -2.75])


@pytest.mark.parametrize("entry", ["reference", "benchmark"])
def test_fno_cpu_composed_layers_use_complete_previous_layer(entry):
    first_matrix = [[1.0, 2.0, 0.0], [-1.0, 0.0, 3.0], [2.0, -1.0, 1.0]]
    first = _constant_fno_output(entry, [1.0, 2.0, -1.0], first_matrix)
    next_matrix = np.array(
        [[0.0, 1.0, 1.0], [2.0, 0.0, -1.0], [1.0, 1.0, 0.0]], dtype=np.float32
    )[:, :, None]
    identity = np.eye(3, dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)
    actual = _fno_cpu_entry(entry)(
        first,
        identity,
        zero,
        next_matrix,
        np.zeros_like(next_matrix),
        identity,
        zero,
        4,
        1,
    )
    _assert_constant_fno_output(actual, [-5.0, 11.0, 1.0])
