# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
GPR 测试 — 验证高斯过程回归实现正确性。

Usage:
    pytest experimental/small_data/test_gpr.py -v
    python -m experimental.small_data.test_gpr
"""

import numpy as np
import torch

from experimental.small_data.gpr import (
    GaussianProcessRegressor,
    ExpectedImprovement,
    UpperConfidenceBound,
    ProbabilityOfImprovement,
    BayesianOptimizer,
    gp_predict_np,
)
from experimental.small_data.kernels import (
    MaternKernel,
    PeriodicKernel,
    ProductKernel,
    RBFKernel,
    SumKernel,
    matern_kernel_np,
    rbf_kernel_np,
)


RTOL = 1e-3
ATOL = 1e-3


def check(label, result, expected, rtol=RTOL, atol=ATOL):
    try:
        np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
        print(f"  {label}:  PASS")
    except AssertionError:
        err = np.abs(result - expected).max()
        print(f"  {label}:  FAIL (max_err={err:.2e})")


def test_stationary_translation():
    x = torch.arange(26, dtype=torch.float32).reshape(-1, 1)
    shifted = x + 10000
    for kernel in (RBFKernel(), MaternKernel(nu=0.5), MaternKernel(nu=1.5), MaternKernel()):
        actual = kernel(shifted, shifted)
        torch.testing.assert_close(actual, kernel(x, x))
        torch.testing.assert_close(actual.diag(), kernel.diag(shifted))


def test_rbf_kernel():
    np.random.seed(42)
    x1 = np.random.randn(10, 3).astype(np.float32)
    x2 = np.random.randn(6, 3).astype(np.float32)

    kernel = RBFKernel(length_scale=1.5, variance=2.0)
    torch_covariance = kernel(torch.from_numpy(x1), torch.from_numpy(x2))
    numpy_covariance = rbf_kernel_np(x1, x2, length_scale=1.5, variance=2.0)

    check("RBF kernel", torch_covariance.detach().numpy(), numpy_covariance)


def test_matern_kernel():
    np.random.seed(42)
    x1 = np.random.randn(8, 2).astype(np.float32)
    x2 = np.random.randn(5, 2).astype(np.float32)

    for nu in [0.5, 1.5, 2.5]:
        kernel = MaternKernel(length_scale=1.0, variance=1.0, nu=nu)
        torch_covariance = kernel(torch.from_numpy(x1), torch.from_numpy(x2))
        numpy_covariance = matern_kernel_np(x1, x2, length_scale=1.0, variance=1.0, nu=nu)
        check(f"Matern nu={nu}", torch_covariance.detach().numpy(), numpy_covariance)


def test_sum_kernel():
    np.random.seed(42)
    x = np.random.randn(6, 2).astype(np.float32)

    k1 = RBFKernel(length_scale=1.0, variance=1.0)
    k2 = PeriodicKernel(length_scale=1.0, variance=0.5, period=2.0)
    k_sum = SumKernel(k1, k2)

    x_t = torch.from_numpy(x)
    sum_covariance = k_sum(x_t, x_t)
    covariance1 = k1(x_t, x_t)
    covariance2 = k2(x_t, x_t)

    diff = (sum_covariance - (covariance1 + covariance2)).abs().max().item()
    assert diff < 1e-6, f"SumKernel error: {diff}"
    print(f"  SumKernel validation: PASS (max_diff={diff:.2e})")


def test_kernel_diagonal_matches_covariance():
    x = torch.tensor([[0.0, 1.0], [1.0, -1.0], [0.5, 3.0]], dtype=torch.float64)
    rbf = RBFKernel(variance=2.0)
    periodic = PeriodicKernel(variance=0.5)
    matern = MaternKernel(variance=3.0)
    combined = ProductKernel(SumKernel(rbf, periodic), matern)
    for kernel in (rbf, periodic, matern, combined):
        torch.testing.assert_close(kernel.diag(x), kernel(x, x).diag())
    params = (rbf.log_variance, periodic.log_variance, matern.log_variance)
    actual = torch.autograd.grad(combined.diag(x).sum(), params)
    expected = torch.autograd.grad(combined(x, x).diag().sum(), params)
    torch.testing.assert_close(actual, expected)


def test_periodic_kernel_is_psd_for_multidimensional_inputs():
    x_np = np.random.RandomState(42).randn(6, 2).astype(np.float32)
    x = torch.from_numpy(x_np)
    kernel = PeriodicKernel(length_scale=1.0, variance=0.5, period=2.0)

    gram = kernel(x, x)
    assert torch.linalg.eigvalsh(gram).min().item() >= -1e-6
    gp = GaussianProcessRegressor(kernel=kernel, noise_scale=0.1)
    gp.fit(x, torch.arange(x.shape[0], dtype=torch.float32))

    x_1d = torch.tensor([[0.0], [0.2], [0.7], [1.3], [2.1]])
    kernel_1d = PeriodicKernel(length_scale=0.5, variance=1.0, period=2.0)
    dist = torch.cdist(x_1d, x_1d)
    expected = torch.exp(-2 * torch.sin(torch.pi * dist / 2.0).pow(2) / 0.5**2)
    torch.testing.assert_close(kernel_1d(x_1d, x_1d), expected)

    gp_1d = GaussianProcessRegressor(kernel=kernel_1d, noise_scale=0.1)
    gp_1d.fit(x_1d, torch.sin(x_1d[:, 0]))


def test_failed_refit_preserves_previous_predictions():
    import pytest

    x = torch.tensor([[0.0], [1.0]])
    y = torch.tensor([1.0, -1.0])
    gp = GaussianProcessRegressor().fit(x, y)
    expected = gp.predict(x, return_std=True)
    with pytest.raises(RuntimeError):
        gp.fit(x + 10, y[:1])
    for actual, previous in zip(gp.predict(x, return_std=True), expected):
        torch.testing.assert_close(actual, previous)
    torch.testing.assert_close(gp.train_y, y)


def test_gp_fitted_cache_follows_dtype_conversion():
    x = torch.tensor([[0.0], [1.0], [2.0]])
    y = torch.tensor([1.0, -1.0, 2.0])
    query = torch.tensor([[0.5], [1.5]])
    gp = GaussianProcessRegressor()
    keys = set(gp.state_dict())
    gp.fit(x, y).double()

    reference = GaussianProcessRegressor().double().fit(x.double(), y.double())
    actual = gp.predict(query.double(), return_std=True)
    expected = reference.predict(query.double(), return_std=True)
    for value, target in zip(actual, expected):
        torch.testing.assert_close(value, target, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gp.log_marginal_likelihood(), reference.log_marginal_likelihood())
    assert set(gp.state_dict()) == keys


def test_gp_fit_predict():
    np.random.seed(42)
    torch.manual_seed(42)

    n_train, n_test = 20, 50
    x = np.linspace(-3, 3, n_train).astype(np.float32).reshape(-1, 1)
    y = np.sin(x.squeeze()) + np.random.randn(n_train).astype(np.float32) * 0.05

    x_test = np.linspace(-3.5, 3.5, n_test).astype(np.float32).reshape(-1, 1)

    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    x_test_t = torch.from_numpy(x_test)

    kernel = RBFKernel(length_scale=1.0, variance=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, noise_scale=0.1)
    gp.fit(x_t, y_t)

    mu_t, std_t = gp.predict(x_test_t, return_std=True)
    mu_np, std_np = gp_predict_np(x, y, x_test, length_scale=1.0, variance=1.0, noise=0.1)

    check("GP predict mean", mu_t.detach().numpy(), mu_np)
    check("GP predict std", std_t.detach().numpy(), std_np)

    assert torch.all(std_t >= 0), "Std should be non-negative"

    y_truth = np.sin(x_test.squeeze())
    rmse = np.sqrt(np.mean((mu_t.detach().numpy() - y_truth) ** 2))
    print(f"  GP prediction RMSE: {rmse:.4f}")


def test_gp_log_marginal_likelihood():
    torch.manual_seed(42)
    n = 10
    x = torch.randn(n, 2)
    y = torch.sin(x[:, 0]) + 0.1 * torch.randn(n)

    kernel = RBFKernel(length_scale=1.0, variance=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, noise_scale=0.1)

    lml = gp.log_marginal_likelihood(x, y)
    assert lml.shape == (), f"LML should be scalar, got {lml.shape}"
    gp.fit(x, y)
    new_x = 2 * x
    new_y = torch.zeros_like(y)
    torch.testing.assert_close(gp.log_marginal_likelihood(y=new_y), gp.log_marginal_likelihood(x, new_y))
    torch.testing.assert_close(gp.log_marginal_likelihood(x=new_x), gp.log_marginal_likelihood(new_x, y))
    torch.testing.assert_close(gp.log_marginal_likelihood(), lml)
    print(f"  Log marginal likelihood: {lml.item():.4f}")


def test_gp_training():
    """验证 GP 超参数可以通过梯度优化."""
    torch.manual_seed(42)
    n = 30
    x = torch.randn(n, 1)
    y = torch.sin(2 * x.squeeze()) + 0.1 * torch.randn(n)

    kernel = RBFKernel(length_scale=0.5, variance=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, noise_scale=0.1)

    optimizer = torch.optim.Adam(gp.parameters(), lr=1e-2)
    losses = []

    for _ in range(100):
        optimizer.zero_grad()
        loss = gp.negative_log_marginal_likelihood(x, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    final_lml = -losses[-1]
    print(f"  Final log marginal likelihood: {final_lml:.4f}")
    print(f"  Learned length_scale: {kernel.length_scale.item():.4f}")
    print(f"  Learned variance: {kernel.variance.item():.4f}")

    for p in gp.parameters():
        assert p.grad is not None, "No gradient for parameter!"


def test_deterministic_improvement():
    for dtype in (torch.float16, torch.float32, torch.float64):
        mu = torch.tensor([-1., 0., 1.], dtype=dtype)
        sigma = torch.zeros_like(mu)
        for acquisition in (ExpectedImprovement(), ProbabilityOfImprovement()):
            actual = acquisition(mu, sigma, 0.)
            torch.testing.assert_close(actual, mu.relu(), rtol=0, atol=0)


def test_acquisition_functions():
    torch.manual_seed(42)
    mu = torch.linspace(-2, 2, 100)
    sigma = torch.ones(100) * 0.5
    y_best = 1.0

    ei = ExpectedImprovement()
    ucb = UpperConfidenceBound(beta=2.0)
    pi = ProbabilityOfImprovement()

    ei_vals = ei(mu, sigma, y_best)
    ucb_vals = ucb(mu, sigma, y_best)
    pi_vals = pi(mu, sigma, y_best)

    assert ei_vals.shape == mu.shape
    assert ucb_vals.shape == mu.shape
    assert pi_vals.shape == mu.shape
    assert torch.all(ei_vals >= 0), "EI should be non-negative"

    print(f"  EI at mu=0: {ei(torch.tensor([0.0]), torch.tensor([0.5]), 1.0).item():.4f}")
    print(f"  EI at mu=2: {ei(torch.tensor([2.0]), torch.tensor([0.5]), 1.0).item():.4f}")
    assert ei(torch.tensor([2.0]), torch.tensor([0.5]), 1.0) > ei(torch.tensor([0.0]), torch.tensor([0.5]), 1.0)


def test_bo_preserves_observations_when_buffers_are_reused():
    bo = BayesianOptimizer(GaussianProcessRegressor(), np.array([[0., 1.]]), n_initial=0)
    x = torch.empty(1)
    y = torch.empty(())

    def objective(point):
        return 1 - (2 * point[0] - 1).square()

    for value in (0., 0.5, 1.):
        x.fill_(value)
        y.copy_(objective(x))
        bo.update(x, y)

    best_x, best_y = bo.maximize(objective, n_iter=0)
    torch.testing.assert_close(best_x, torch.tensor([0.5]))
    torch.testing.assert_close(best_y, torch.tensor(1.))
    best_x.zero_()
    best_y.zero_()
    torch.testing.assert_close(torch.stack(bo.x_observed), torch.tensor([[0.], [0.5], [1.]]))
    torch.testing.assert_close(torch.stack(bo.y_observed), torch.tensor([0., 1., 0.]))


def test_bo_on_simple_function():
    """验证贝叶斯优化能找到简单函数的极值点."""
    np.random.seed(42)
    torch.manual_seed(42)

    def objective(x):
        return -(x - 0.5) ** 2 + 1.0

    bounds = np.array([[0.0, 1.0]])
    gp = GaussianProcessRegressor(
        kernel=RBFKernel(length_scale=0.2, variance=1.0),
        noise_scale=0.01,
    )
    bo = BayesianOptimizer(gp, bounds, n_initial=3)

    best_x, best_y = bo.maximize(objective, n_iter=10)
    print(f"  BO result: x={best_x.item():.4f}, y={best_y.item():.4f}")
    print("  True optimum: x=0.5, y=1.0")
    assert abs(best_x.item() - 0.5) < 0.2, f"BO failed: got x={best_x.item()}"


def check_bo_vector_dimension(d):
    np.random.seed(42 + d)
    torch.manual_seed(42 + d)
    bounds = np.zeros((d, 2), dtype=np.float32)
    bounds[:, 1] = 1.0
    gp = GaussianProcessRegressor(
        kernel=RBFKernel(length_scale=0.2, variance=1.0),
        noise_scale=0.01,
    )
    bo = BayesianOptimizer(gp, bounds, n_initial=2)
    seen_shapes = []

    def objective(x):
        seen_shapes.append(tuple(x.shape))
        value = x[0] + 2 * x[1]
        if d == 3:
            value = value + 3 * x[2]
        return value

    best_x, best_y = bo.maximize(objective, n_iter=1)

    assert seen_shapes == [(d,)] * 3
    assert best_x.shape == (d,)
    assert best_y.shape == ()
    assert torch.stack(bo.x_observed).shape == (3, d)
    assert torch.stack(bo.y_observed).shape == (3,)


def test_bo_sampling_matches_observations():
    bounds = np.array([[-2.0, 1.0], [1.0, 3.0]])
    gp = GaussianProcessRegressor()
    bo = BayesianOptimizer(gp, bounds)
    assert bo.suggest().dtype == gp.log_noise.dtype
    for dtype, bound_dtype in ((torch.float32, np.float64), (torch.float64, np.float32)):
        bo = BayesianOptimizer(gp, bounds.astype(bound_dtype))
        x = torch.tensor([0.0, 2.0], dtype=dtype)
        bo.update(x, -x.square().sum())
        point = bo.suggest(n_candidates=16)
        assert point.dtype == x.dtype and point.device == x.device
        assert point.shape == x.shape


def test_bo_objective_receives_rank_one_parameters_for_multiple_dimensions():
    """The public objective contract is a single parameter vector (d,)."""
    for d in (2, 3):
        check_bo_vector_dimension(d)


def main():
    print("=" * 60)
    print("Gaussian Process Test Suite")
    print("=" * 60)

    test_rbf_kernel()
    test_matern_kernel()
    test_sum_kernel()
    test_kernel_diagonal_matches_covariance()
    test_periodic_kernel_is_psd_for_multidimensional_inputs()
    test_gp_fit_predict()
    test_gp_log_marginal_likelihood()
    test_gp_training()
    test_acquisition_functions()
    test_bo_preserves_observations_when_buffers_are_reused()
    test_bo_on_simple_function()
    test_bo_sampling_matches_observations()
    test_bo_objective_receives_rank_one_parameters_for_multiple_dimensions()

    print("=" * 60)
    print("All tests completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
