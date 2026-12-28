# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
Gaussian Process Regression (GPR) — PyTorch Reference Implementation.

Core components:
- GP 回归预测 (均值 + 方差)
- 对数边际似然优化
- 贝叶斯优化采集函数 (EI, UCB, PI)

参考实现可后续迁移到 Ascend C 的关键计算模式：
  · 核函数矩阵构建 (数据并行友好)
  · Cholesky 分解 (三角求解)
  · 采集函数计算 (逐点并行)
"""

import torch
import torch.nn as nn
import numpy as np

from .kernels import Kernel, RBFKernel


# ============================================================================
# 高斯过程回归
# ============================================================================

class GaussianProcessRegressor(nn.Module):
    """
    Exact Gaussian Process Regression.

    Args:
        kernel: Kernel instance.
        noise_scale: Initial noise (likelihood) standard deviation.
        optimize_noise: Whether to optimize the noise parameter.
    """

    def __init__(self, kernel: Kernel = None, noise_scale: float = 0.1,
                 optimize_noise: bool = True):
        super().__init__()
        self.kernel = kernel or RBFKernel()
        self.log_noise = nn.Parameter(
            torch.log(torch.tensor(noise_scale)),
            requires_grad=optimize_noise,
        )
        # Move fitted tensors with the module without adding training data to state_dict.
        for name in ("train_x", "train_y", "_L", "_alpha"):
            self.register_buffer(name, None, persistent=False)

    @property
    def noise(self):
        return torch.exp(self.log_noise)

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "GaussianProcessRegressor":
        """
        Fit GP model. Computes and caches the Cholesky decomposition.

        Args:
            x: (n, d) — training inputs
            y: (n,) — training targets

        Returns:
            self
        """
        n = x.shape[0]
        covariance = self.kernel(x, x)
        covariance = covariance + self.noise ** 2 * torch.eye(n, device=x.device, dtype=x.dtype)

        cholesky = torch.linalg.cholesky(covariance)
        alpha = torch.cholesky_solve(y.unsqueeze(-1), cholesky)

        self.train_x = x
        self.train_y = y
        # Retain the fitted cache key used in serialized model instances.
        setattr(self, "_L", cholesky)
        self._alpha = alpha.squeeze(-1)

        return self

    def predict(self, x: torch.Tensor, return_std: bool = False) -> tuple:
        """
        Make predictions.

        Args:
            x: (m, d) — test inputs
            return_std: whether to return predictive standard deviation

        Returns:
            mu: (m,) — predictive mean
            std: (m,) — predictive std (if return_std=True)
        """
        if not hasattr(self, 'train_x') or self.train_x is None:
            raise RuntimeError("GP model has not been fitted. Call fit() before predict().")
        cross_covariance = self.kernel(x, self.train_x)
        mu = cross_covariance @ self._alpha

        if not return_std:
            return mu, None

        test_covariance = self.kernel(x, x)
        v = torch.linalg.solve(getattr(self, "_L"), cross_covariance.T)
        var = test_covariance.diag() - (v ** 2).sum(0)
        var = var.clamp(min=0.0)
        return mu, var.sqrt()

    def log_marginal_likelihood(self, x: torch.Tensor = None,
                                 y: torch.Tensor = None) -> torch.Tensor:
        """
        Compute log marginal likelihood.

        Args:
            x: (n, d) — training inputs (use cached if None)
            y: (n,) — training targets (use cached if None)

        Returns:
            lml: scalar — log marginal likelihood
        """
        if x is None or y is None:
            if getattr(self, "train_x", None) is None or getattr(self, "train_y", None) is None:
                raise RuntimeError(
                    "GP model has not been fitted. Call fit() first, "
                    "or pass (x, y) explicitly to log_marginal_likelihood()."
                )
            if x is None:
                x = self.train_x
            if y is None:
                y = self.train_y

        n = x.shape[0]
        covariance = self.kernel(x, x)
        covariance = covariance + self.noise ** 2 * torch.eye(n, device=x.device, dtype=x.dtype)

        cholesky = torch.linalg.cholesky(covariance)
        alpha = torch.cholesky_solve(y.unsqueeze(-1), cholesky).squeeze(-1)

        lml = -0.5 * (y @ alpha)
        lml = lml - cholesky.diag().log().sum()
        lml = lml - 0.5 * n * torch.log(2 * torch.tensor(torch.pi, device=x.device))

        return lml

    def negative_log_marginal_likelihood(self, x: torch.Tensor = None,
                                          y: torch.Tensor = None) -> torch.Tensor:
        """Convenience: negative LML for minimization."""
        return -self.log_marginal_likelihood(x, y)


# ============================================================================
# 贝叶斯优化采集函数
# ============================================================================

class AcquisitionFunction:
    """Base class for Bayesian optimization acquisition functions."""

    def __call__(self, mu: torch.Tensor, sigma: torch.Tensor,
                 y_best: float) -> torch.Tensor:
        raise NotImplementedError


class ExpectedImprovement(AcquisitionFunction):
    """
    Expected Improvement (EI) 采集函数.

    EI(x) = E[max(f(x) - f*, 0)]
           = (μ - f*) * Φ(γ) + σ * φ(γ)
    where γ = (μ - f*) / σ
    """

    def __call__(self, mu: torch.Tensor, sigma: torch.Tensor,
                 y_best: float) -> torch.Tensor:
        deterministic = sigma == 0
        sigma = torch.where(deterministic, torch.ones_like(sigma), sigma.clamp(min=1e-10))
        gamma = (mu - y_best) / sigma
        sqrt2 = torch.tensor(1.4142135623730951, device=mu.device, dtype=mu.dtype)
        sqrt2pi = torch.tensor(2.5066282746310002, device=mu.device, dtype=mu.dtype)
        phi = torch.exp(-0.5 * gamma ** 2) / sqrt2pi
        cdf = 0.5 * (1 + torch.erf(gamma / sqrt2))
        ei = (mu - y_best) * cdf + sigma * phi
        return torch.where(deterministic, (mu - y_best).relu(), ei.clamp(min=0.0))


class UpperConfidenceBound(AcquisitionFunction):
    """
    Upper Confidence Bound (UCB).

    Add the standard deviation scaled by beta to the predicted mean.
    """

    def __init__(self, beta: float = 2.0):
        self.beta = beta

    def __call__(self, mu: torch.Tensor, sigma: torch.Tensor,
                 y_best: float) -> torch.Tensor:
        return mu + self.beta * sigma


class ProbabilityOfImprovement(AcquisitionFunction):
    """
    Probability of Improvement (PI).

    Apply the standard normal CDF to the standardized predicted improvement.
    """

    def __call__(self, mu: torch.Tensor, sigma: torch.Tensor,
                 y_best: float) -> torch.Tensor:
        deterministic = sigma == 0
        sigma = torch.where(deterministic, torch.ones_like(sigma), sigma.clamp(min=1e-10))
        gamma = (mu - y_best) / sigma
        sqrt2 = torch.tensor(1.4142135623730951, device=mu.device, dtype=mu.dtype)
        probability = 0.5 * (1 + torch.erf(gamma / sqrt2))
        return torch.where(deterministic, (mu > y_best).to(probability.dtype), probability)


# ============================================================================
# 贝叶斯优化器
# ============================================================================

class BayesianOptimizer:
    """
    基于 GP 的贝叶斯优化器。

    Args:
        gp: GaussianProcessRegressor instance.
        bounds: (n_dims, 2) — search bounds [lower, upper] for each dimension.
        acquisition: Acquisition function.
        n_initial: Number of initial random points.
    """

    def __init__(
        self,
        gp: GaussianProcessRegressor,
        bounds: np.ndarray,
        acquisition: AcquisitionFunction = None,
        n_initial: int = 5,
    ):
        self.gp = gp
        self.bounds = bounds
        self.acquisition = acquisition or ExpectedImprovement()
        self.n_initial = n_initial
        self.x_observed = []
        self.y_observed = []

    def suggest(self, n_candidates: int = 1000) -> torch.Tensor:
        """
        Suggest next point to evaluate.

        Args:
            n_candidates: number of random candidates to evaluate acquisition on.

        Returns:
            x_next: (d,) tensor matching the stacked inputs, or the GP parameters before observations.
        """
        x_train = torch.stack(self.x_observed) if self.x_observed else None
        y_train = torch.stack(self.y_observed) if self.y_observed else None

        if x_train is None:
            return self._sample_points(1)[0]

        self.gp.fit(x_train, y_train)
        y_best = y_train.max().item()

        x_cand = self._sample_points(n_candidates, x_train)

        mu, sigma = self.gp.predict(x_cand, return_std=True)
        acq = self.acquisition(mu, sigma, y_best)
        return x_cand[acq.argmax()]

    def update(self, x: torch.Tensor, y: torch.Tensor):
        """Store a snapshot of one observed point and its scalar objective value."""
        target = torch.as_tensor(y, dtype=x.dtype, device=x.device)
        if target.numel() != 1:
            raise ValueError(
                f"objective value must be scalar, got shape {tuple(target.shape)}"
            )
        # Callers may refill the same buffers for the next experiment.
        point = x.clone()
        value = target.reshape(()).clone()
        self.x_observed.append(point)
        self.y_observed.append(value)

    def maximize(self, objective, n_iter: int = 20):
        """
        Run Bayesian optimization.

        Args:
            objective: callable that takes (d,) tensor and returns scalar.
            n_iter: number of BO iterations.

        Returns:
            best_x: best found parameters.
            best_y: best found value.
        """
        for _ in range(self.n_initial):
            x = self._sample_points(1)[0]
            y = objective(x)
            self.update(x, y)

        for _ in range(n_iter):
            x_next = self.suggest()
            y_next = objective(x_next)
            self.update(x_next, y_next)

        best_idx = torch.argmax(torch.stack(self.y_observed))
        # Keep the history intact if the caller edits the returned optimum.
        return self.x_observed[best_idx].clone(), self.y_observed[best_idx].clone()

    def _sample_points(self, count: int, ref: torch.Tensor = None) -> torch.Tensor:
        """Match observations, or use the GP parameter device and dtype before the first update."""
        if ref is None:
            ref = self.x_observed[0] if self.x_observed else self.gp.log_noise
        bounds = torch.as_tensor(self.bounds, device=ref.device, dtype=ref.dtype)
        unit = torch.rand(count, bounds.shape[0], device=ref.device, dtype=ref.dtype)
        return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])


# ============================================================================
# NumPy reference implementations
# ============================================================================

def gp_predict_np(x_train: np.ndarray, y_train: np.ndarray,
                  x_test: np.ndarray, length_scale: float = 1.0,
                  variance: float = 1.0, noise: float = 0.1) -> tuple:
    """NumPy reference for GP prediction."""
    n = x_train.shape[0]

    covariance = variance * np.exp(
        -0.5 * np.sum((x_train[:, None] - x_train[None]) ** 2, axis=-1) / length_scale ** 2
    )
    covariance += noise ** 2 * np.eye(n)

    cholesky = np.linalg.cholesky(covariance)
    alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, y_train))

    cross_covariance = variance * np.exp(
        -0.5 * np.sum((x_test[:, None] - x_train[None]) ** 2, axis=-1) / length_scale ** 2
    )
    mu = cross_covariance @ alpha

    test_covariance = variance * np.ones(x_test.shape[0])
    v = np.linalg.solve(cholesky, cross_covariance.T)
    var = test_covariance - np.sum(v ** 2, axis=0)

    return mu, np.sqrt(np.clip(var, 0, None))
