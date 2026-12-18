# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Numerical consistency across precisions and devices.

On Ascend the statistics run in float32 (see ``matrca.device.compute_dtype``),
on CPU in float64. These tests pin down that the float32 path gives the same
causal structure and SHAP ranking as the float64 path, and – when an
accelerator (NPU or CUDA) is present – that it reproduces the CPU results.
Accelerator-only tests are skipped automatically on CPU-only machines.
"""
import math

import numpy as np
import pytest
import torch

from matrca import causal_discovery
from matrca.causal_discovery import fisher_z_pvalues, pc_skeleton, pc_torch
from matrca.counterfactual import CounterfactualProblem, optimize_counterfactuals
from matrca.data import load_dataset
from matrca.device import compute_dtype, select_device
from matrca.domain import load_domain
from matrca.explain import permutation_shap
from matrca.model import TabularSurrogate

ACCEL = select_device("auto")
needs_accel = pytest.mark.skipif(ACCEL.type == "cpu", reason="no NPU/CUDA device available")


def random_dag_data(p, n, seed):
    rng = np.random.RandomState(seed)
    w = np.triu(rng.randn(p, p) * (rng.rand(p, p) < 0.3), 1)
    x = np.zeros((n, p))
    for j in range(p):
        x[:, j] = x @ w[:, j] + rng.randn(n)
    return x[:, rng.permutation(p)]


@pytest.fixture(scope="module")
def alloy_model():
    dom = load_domain("domains/aluminium_7xxx.yaml")
    ds, _ = load_dataset(dom)
    model = TabularSurrogate(dom.feature_names, ds.cardinalities(), max_epochs=500, patience=80,
                             device="cpu").fit(ds.x, ds.y)
    return dom, ds, model


def test_compute_dtype_policy():
    assert compute_dtype(torch.device("cpu")) == torch.float64

    class FakeNPU:  # torch.device("npu") only parses once torch_npu is imported
        type = "npu"
    assert compute_dtype(FakeNPU()) == torch.float32


def test_fisher_z_matches_scipy_formula():
    """Batched p-values equal the textbook Fisher-Z formula evaluated with numpy."""
    data = random_dag_data(6, 500, 1)
    corr = np.corrcoef(data, rowvar=False)
    tests = np.array([[0, 1, 2, 3], [1, 4, 0, 5], [2, 5, 1, 3]])
    pv = fisher_z_pvalues(torch.as_tensor(corr), torch.as_tensor(tests), 500, 2).numpy()
    for row, p_batched in zip(tests, pv):
        sub = np.linalg.inv(corr[np.ix_(row, row)])
        r = -sub[0, 1] / math.sqrt(sub[0, 0] * sub[1, 1])
        z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(500 - 2 - 3)
        assert p_batched == pytest.approx(math.erfc(abs(z) / math.sqrt(2)), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_pc_float32_equals_float64(monkeypatch, seed):
    """The NPU precision (float32) yields the same skeleton as float64 away from the α boundary."""
    data = random_dag_data(10, 1000, seed)
    adj64, _, _ = pc_skeleton(data, 0.05, torch.device("cpu"))
    monkeypatch.setattr(causal_discovery, "compute_dtype", lambda _dev: torch.float32)
    adj32, _, _ = pc_skeleton(data, 0.05, torch.device("cpu"))
    assert (adj64 == adj32).all()


def _top_features(phi, k=3):
    return set(np.argsort(-np.abs(phi).mean(0))[:k])


def test_shap_float32_inputs_stable(alloy_model):
    """SHAP is computed from float32 surrogate outputs; antithetic seeds change values only marginally."""
    dom, ds, model = alloy_model
    bg, x = ds.x[:40], ds.x[100:102]
    phi_a, _, _ = permutation_shap(model, x, bg, n_perm=128, seed=1)
    phi_b, _, _ = permutation_shap(model, x, bg, n_perm=128, seed=2)
    assert np.corrcoef(phi_a.ravel(), phi_b.ravel())[0, 1] > 0.995
    assert _top_features(phi_a) == _top_features(phi_b)


def test_chunk_size_does_not_change_shap(alloy_model):
    _, ds, model = alloy_model
    bg, x = ds.x[:30], ds.x[200:201]
    big, _, _ = permutation_shap(model, x, bg, n_perm=16, chunk_rows=10 ** 7)
    small, _, _ = permutation_shap(model, x, bg, n_perm=16, chunk_rows=400)
    np.testing.assert_allclose(big, small, rtol=1e-6, atol=1e-6)


def test_predict_chunking_consistent(alloy_model):
    _, ds, model = alloy_model
    x = torch.as_tensor(ds.x, dtype=torch.float32)
    full = model.predict_batched(x)
    model.predict_chunk, old = 37, model.predict_chunk
    try:
        chunked = model.predict_batched(x)
    finally:
        model.predict_chunk = old
    torch.testing.assert_close(full, chunked)


# ── accelerator vs CPU (skipped without NPU/CUDA) ─────────────────────────
@needs_accel
def test_accelerator_predictions_match_cpu(alloy_model, tmp_path):
    _, ds, model = alloy_model
    path = tmp_path / "m.pt"
    model.save(path)
    on_accel = TabularSurrogate.load(path, device=ACCEL.type)
    np.testing.assert_allclose(on_accel.predict(ds.x), model.predict(ds.x), rtol=1e-3, atol=1e-2)


@needs_accel
def test_accelerator_shap_matches_cpu(alloy_model, tmp_path):
    _, ds, model = alloy_model
    path = tmp_path / "m.pt"
    model.save(path)
    on_accel = TabularSurrogate.load(path, device=ACCEL.type)
    bg, x = ds.x[:40], ds.x[100:103]
    phi_cpu, _, _ = permutation_shap(model, x, bg, n_perm=32, seed=3)
    phi_acc, _, _ = permutation_shap(on_accel, x, bg, n_perm=32, seed=3)
    np.testing.assert_allclose(phi_acc, phi_cpu, rtol=1e-2, atol=0.05 * np.abs(phi_cpu).max())


@needs_accel
def test_accelerator_pc_matches_cpu():
    data = random_dag_data(20, 3000, 11)
    adj_c, arr_c, _, _ = pc_torch(data, 0.05, torch.device("cpu"))
    adj_a, arr_a, _, _ = pc_torch(data, 0.05, ACCEL)
    assert (adj_c == adj_a).all() and (arr_c == arr_a).all()


@needs_accel
def test_accelerator_counterfactual_feasible(alloy_model, tmp_path):
    dom, ds, model = alloy_model
    path = tmp_path / "m.pt"
    model.save(path)
    on_accel = TabularSurrogate.load(path, device=ACCEL.type)
    q = int(np.argmin(model.predict(ds.x)))
    vary = ["Zn", "Mg", "aging_temp"]
    bounds = {f: dom.tunable_bounds()[f] for f in vary}
    b_all = {f.name: tuple(f.bounds) for f in dom.features if f.bounds}
    target = float(model.predict(ds.x).mean())
    problem = CounterfactualProblem(dom.feature_names, vary, bounds, target, "maximize", dom.constraints, b_all)
    cf, _ = optimize_counterfactuals(on_accel, ds.x[q], problem)
    assert all(p.grad is None for p in on_accel.net.parameters())
    assert len(cf) and (model.predict(cf[dom.feature_names]) >= target - 1.0).all()
