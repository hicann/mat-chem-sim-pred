# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Unit tests for the device kernels (SHAP, PC, counterfactuals) and the surrogate."""
import numpy as np
import pytest
import torch

from matrca.causal_discovery import edges_from_cpdag, pc_torch
from matrca.counterfactual import CounterfactualOptions, CounterfactualProblem, optimize_counterfactuals
from matrca.device import run_with_cpu_fallback, select_device
from matrca.domain import ConstraintSpec
from matrca.explain import h_statistics, permutation_shap, shap_stability
from matrca.model import TabularSurrogate


class LinearModel:
    """Differentiable linear 'surrogate' with the TabularSurrogate tensor API."""
    device = torch.device("cpu")

    def __init__(self, w, b=0.0):
        self.w = torch.as_tensor(w, dtype=torch.float32)
        self.b = b

    def predict_tensor(self, x):
        return x.float() @ self.w + self.b

    def predict_batched(self, x):
        with torch.no_grad():
            return self.predict_tensor(x)


class ProductModel(LinearModel):
    def predict_tensor(self, x):
        return x[:, 0] * x[:, 1]


def random_dag_data(p, n, seed):
    rng = np.random.RandomState(seed)
    w = np.triu(rng.randn(p, p) * (rng.rand(p, p) < 0.3), 1)
    x = np.zeros((n, p))
    for j in range(p):
        x[:, j] = x @ w[:, j] + rng.randn(n)
    return x[:, rng.permutation(p)]


# ── device ───────────────────────────────────────────────────────────────
def test_device_selection_and_fallback():
    assert select_device("cpu").type == "cpu"
    dev = select_device("auto")
    assert dev.type in ("cpu", "cuda", "npu")
    if dev.type == "cpu":
        with pytest.warns(UserWarning):
            assert select_device("npu").type == "cpu"
    with pytest.raises(ValueError):
        select_device("tpu")


def test_run_with_cpu_fallback_passthrough():
    t = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(run_with_cpu_fallback(torch.linalg.inv, t), t)


# ── SHAP ─────────────────────────────────────────────────────────────────
def test_shap_exact_for_linear_model():
    rng = np.random.RandomState(0)
    w = rng.randn(6)
    bg, x = rng.randn(30, 6), rng.randn(4, 6)
    phi, base, rows = permutation_shap(LinearModel(w), x, bg, n_perm=8)
    np.testing.assert_allclose(phi, w * (x - bg.mean(0)), atol=1e-5)
    assert base == pytest.approx(float(bg.mean(0) @ w), abs=1e-5)
    assert rows == 4 * 8 * 7 * 30


def test_shap_efficiency_nonlinear():
    rng = np.random.RandomState(1)
    model = ProductModel(np.zeros(3))
    bg, x = rng.randn(20, 3), rng.randn(3, 3)
    phi, base, _ = permutation_shap(model, x, bg, n_perm=6, chunk_rows=50)  # forces chunking
    f_x = x[:, 0] * x[:, 1]
    np.testing.assert_allclose(phi.sum(1), f_x - base, atol=1e-5)
    assert np.allclose(phi[:, 2], 0, atol=1e-6)


def test_shap_matches_shap_library():
    shap = pytest.importorskip("shap")
    rng = np.random.RandomState(2)
    model = ProductModel(np.zeros(4))
    bg, x = rng.randn(25, 4), rng.randn(2, 4)
    phi, _, _ = permutation_shap(model, x, bg, n_perm=64)

    def f(arr):
        return np.asarray(arr)[:, 0] * np.asarray(arr)[:, 1]
    ref = shap.PermutationExplainer(f, bg, seed=0)(x, max_evals=2000).values
    assert np.corrcoef(phi.ravel(), ref.ravel())[0, 1] > 0.999


def test_stability_and_h_statistic():
    rng = np.random.RandomState(3)
    bg, x = rng.randn(20, 3), rng.randn(50, 3)
    cv, mat = shap_stability(LinearModel([1.0, 2.0, 0.0]), x[0], bg, np.ones(3), n_runs=5, n_perm=4)
    assert mat.shape == (5, 3) and cv[0] < 0.1 and cv[2] == 0.0
    h_add = h_statistics(LinearModel([1.0, 1.0, 0.0]), x, [(0, 1)], n_grid=4)[0]
    h_mul = h_statistics(ProductModel(np.zeros(3)), x, [(0, 1)], n_grid=4)[0]
    assert h_add < 1e-8 and h_mul > 0.5


# ── PC ───────────────────────────────────────────────────────────────────
def test_pc_recovers_collider():
    rng = np.random.RandomState(4)
    a, b = rng.randn(2000), rng.randn(2000)
    c = a + b + 0.3 * rng.randn(2000)
    adj, arrow, sepsets, _ = pc_torch(np.c_[a, b, c], 0.01)
    edges = set(edges_from_cpdag(adj, arrow, ["a", "b", "c"]))
    assert edges == {("a", "c", "directed"), ("b", "c", "directed")}
    assert sepsets[(0, 1)] == set()


@pytest.mark.parametrize("seed", range(6))
def test_pc_matches_causallearn(seed):
    pytest.importorskip("causallearn")
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import fisherz
    data = random_dag_data(6 + seed, 400, seed)
    g = pc(data, alpha=0.05, indep_test=fisherz, stable=True, uc_rule=0, uc_priority=2,
           show_progress=False).G.graph
    adj, arrow, _, _ = pc_torch(data, 0.05)
    assert (adj == (g != 0)).all()
    assert (arrow == (((g == -1) & (g.T == 1)) | ((g == 1) & (g.T == 1)))).all()


# ── counterfactuals ──────────────────────────────────────────────────────
def test_signed_ratio_constraint():
    from matrca.counterfactual import constraint_violation

    con = ConstraintSpec(type="ratio", numerator="a", denominator="b", min=0.0, max=1.0)
    x = torch.tensor([[-1., -2.], [1., -2.], [0., 0.], [1., 2.]], requires_grad=True)
    violation = constraint_violation(x, [con], {"a": 0, "b": 1}, {})
    assert (violation == 0).tolist() == [True, False, False, True]
    violation.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_counterfactual_reaches_target_with_ratio_constraint():
    names = ["a", "b", "c"]
    model = LinearModel([1.0, 2.0, 0.0])
    con = [ConstraintSpec(type="ratio", numerator="a", denominator="c", min=0.0, max=0.5)]
    problem = CounterfactualProblem(names, ["a", "b"], {"a": (0, 5), "b": (0, 5)}, 6.0, "maximize", con)
    cf, stats = optimize_counterfactuals(model, [1.0, 1.0, 4.0], problem, CounterfactualOptions(n_cf=3))
    assert stats["n_feasible"] > 0 and len(cf) >= 1
    assert (cf["predicted"] >= 6.0 - 1e-3).all()
    assert (cf["a"] / cf["c"] <= 0.5 + 1e-6).all()
    assert cf["a"].between(0, 5).all() and cf["b"].between(0, 5).all()


def test_counterfactual_sum_balance_and_minimize():
    names = ["x", "y", "bal"]
    model = LinearModel([3.0, 1.0, 0.0])
    con = [ConstraintSpec(type="sum", features=names, total=10.0, balance="bal", tol=1e-3)]
    problem = CounterfactualProblem(names, ["x", "y"], {"x": (0, 6), "y": (0, 6)}, 6.0, "minimize", con,
                                    bounds_all={"bal": (2.0, 9.0)})
    cf, _ = optimize_counterfactuals(model, [4.0, 1.0, 5.0], problem, CounterfactualOptions(n_cf=2))
    assert len(cf) >= 1
    assert (cf["predicted"] <= 6.0 + 1e-3).all()
    np.testing.assert_allclose(cf[names].sum(1), 10.0, atol=1e-3)
    assert cf["bal"].between(2.0, 9.0).all()
    assert (cf["n_changed"] <= 1).all()   # sparsification: lowering x alone is enough


@pytest.mark.parametrize("reverse", [False, True])
def test_counterfactual_keeps_best_recipe_in_each_bin(monkeypatch, reverse):
    # The first bin favours fewer edits, the second favours a smaller edit.
    candidates = [[0.0, 0.0], [0.195, 0.005], [0.205, 0.0], [0.409, 0.0], [0.395, 0.0]]
    if reverse:
        candidates.reverse()
    monkeypatch.setattr("matrca.counterfactual._RecipeSearch.optimise",
                        lambda self, opts: torch.tensor(candidates))
    names = ["x", "y"]
    problem = CounterfactualProblem(names, names, {"x": (0, 1), "y": (0, 1)}, 0.2)
    cf, stats = optimize_counterfactuals(LinearModel([1.0, 1.0]), [0.0, 0.0], problem)
    assert stats["n_feasible"] == 4
    np.testing.assert_allclose(cf[names].to_numpy(), [[0.205, 0.0], [0.395, 0.0]])


def test_counterfactual_unreachable_returns_empty():
    problem = CounterfactualProblem(["a"], ["a"], {"a": (0, 1)}, 100.0, "maximize")
    cf, stats = optimize_counterfactuals(LinearModel([1.0]), [0.0], problem,
                                         CounterfactualOptions(steps=20, n_restarts=4))
    assert cf.empty and stats["n_feasible"] == 0


# ── surrogate ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("prediction, expected", [(2., 1.), (3., 0.)])
def test_constant_target_score(monkeypatch, prediction, expected):
    model = TabularSurrogate(["x"], {}, device="cpu")
    monkeypatch.setattr(model, "predict", lambda x: np.full(len(x), prediction))
    assert model.score([[0.], [1.]], np.array([2., 2.])) == expected
    assert model.score([[0.]], np.array([2.])) == expected


def test_surrogate_needs_training_rows_after_validation_split():
    model = TabularSurrogate(["x"], {}, device="cpu")
    with pytest.raises(ValueError, match="no training rows"):
        model.fit([[1.0]], [1.0])


@pytest.mark.parametrize("change", ["features", "target"])
def test_validation_rows_do_not_affect_first_training_epoch(change):
    x = np.arange(12, dtype=np.float32)[:, None]
    y = 2 * x[:, 0] + 1
    val = np.random.RandomState(42).permutation(len(y))[:3]

    def fit_once():
        return TabularSurrogate(["x"], {}, hidden=(8,), max_epochs=1, val_fraction=0.25,
                                device="cpu", seed=42).fit(x, y)

    # With one epoch there is no choice of checkpoints for early stopping.
    expected = fit_once().predict(x).copy()
    original = x.copy()
    if change == "features":
        x[val] += 100
    else:
        y[val] += 100
    np.testing.assert_allclose(fit_once().predict(original), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("arch", ["mlp", "ft_transformer"])
def test_surrogate_fit_predict_grad_save(tmp_path, arch):
    rng = np.random.RandomState(5)
    n = 300
    x = np.c_[rng.randn(n), rng.randn(n), rng.randint(0, 3, n)]
    y = 2 * x[:, 0] - x[:, 1] + np.array([0.0, 1.0, -1.0])[x[:, 2].astype(int)] + 0.1 * rng.randn(n)
    model = TabularSurrogate(["a", "b", "k"], {"k": 3}, arch=arch, max_epochs=400, patience=60,
                             lr=3e-3, device="cpu").fit(x[:250], y[:250])
    score = model.score(x[250:], y[250:])
    assert score > 0.8
    assert model.score(x[250:], y[250:, None]) == pytest.approx(score)
    with pytest.raises(ValueError, match="one target per prediction"):
        model.score(x[250:], y[250:251])
    xt = torch.tensor(x[:5], dtype=torch.float32, requires_grad=True)
    model.predict_tensor(xt).sum().backward()
    assert torch.isfinite(xt.grad[:, :2]).all() and xt.grad[:, :2].abs().sum() > 0
    path = tmp_path / "m.pt"
    model.save(path)
    loaded = TabularSurrogate.load(path, device="cpu")
    np.testing.assert_allclose(loaded.predict(x[:20]), model.predict(x[:20]), rtol=1e-5, atol=1e-5)
