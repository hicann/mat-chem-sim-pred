# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Layer 3 kernel: gradient-based counterfactual recipe optimisation on the device.

Many candidate recipes (restarts) are optimised in parallel with Adam through
the differentiable surrogate. Each candidate minimises

    shortfall to the target property
  + λ · normalised L1 change of the tunable features
  + μ · constraint violations (ratio limits, sum balance, balance-feature bounds)

while being projected back into the process bounds after every step. Feasible
candidates are then sparsified (changes that are not needed are reverted) and
ranked by how little they change the recipe.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch


def _apply_balance(x, constraints, idx):
    """Sum constraints with a balance feature: balance = total - sum(other members)."""
    for con in constraints:
        if con.type == "sum" and con.balance:
            others = [idx[f] for f in con.features if f != con.balance]
            x[:, idx[con.balance]] = con.total - x[:, others].sum(1)
    return x


def constraint_violation(x, constraints, idx, bounds_all):
    """Per-row non-negative violation (0 when every constraint holds)."""
    viol = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    for con in constraints:
        if con.type == "ratio":
            denominator = x[:, idx[con.denominator]]
            zero = denominator == 0
            ratio = x[:, idx[con.numerator]] / denominator.masked_fill(zero, 1)
            viol = viol + zero.to(x.dtype)
            if con.min is not None:
                viol = viol + torch.relu(con.min - ratio)
            if con.max is not None:
                viol = viol + torch.relu(ratio - con.max)
        elif con.type == "sum":
            members = [idx[f] for f in con.features]
            gap = torch.abs(x[:, members].sum(1) - con.total)
            viol = viol + torch.relu(gap - con.tol) / max(abs(con.total), 1.0)
            if con.balance and con.balance in bounds_all:
                low, high = bounds_all[con.balance]
                b = x[:, idx[con.balance]]
                viol = viol + (torch.relu(low - b) + torch.relu(b - high)) / max(high - low, 1e-9)
    return viol


@dataclass
class CounterfactualProblem:
    """What to search for.

    Attributes:
        feature_names: all features in model input order.
        vary: names of tunable features.
        bounds: {feature: (low, high)} for every feature in ``vary``.
        target_value: property value the recipe must reach.
        direction: ``maximize`` (pred >= target) or ``minimize`` (pred <= target).
        constraints: ConstraintSpec list from the domain pack.
        bounds_all: bounds of non-tunable features referenced by constraints (e.g. balance element).
    """

    feature_names: Sequence[str]
    vary: Sequence[str]
    bounds: dict
    target_value: float
    direction: str = "maximize"
    constraints: Sequence = ()
    bounds_all: Optional[dict] = field(default=None)


@dataclass
class CounterfactualOptions:
    """Optimiser budget and loss weights."""

    n_cf: int = 3
    n_restarts: int = 64
    steps: int = 300
    lr: float = 0.05
    l1_weight: float = 0.05
    penalty: float = 50.0
    seed: int = 42


class _RecipeSearch:
    """Device tensors shared by the optimisation, sparsification and result assembly steps."""

    def __init__(self, model, x0, problem):
        dev = model.device
        self.model = model
        self.problem = problem
        self.vary = list(problem.vary)
        self.idx = {n: i for i, n in enumerate(problem.feature_names)}
        self.bounds_all = dict(problem.bounds_all or {})
        self.v_idx = torch.as_tensor([self.idx[f] for f in self.vary], device=dev)
        self.low = torch.as_tensor([problem.bounds[f][0] for f in self.vary], dtype=torch.float32, device=dev)
        high = torch.as_tensor([problem.bounds[f][1] for f in self.vary], dtype=torch.float32, device=dev)
        self.span = torch.clamp(high - self.low, min=1e-9)
        self.x0 = np.asarray(x0, dtype=np.float64)
        self.x_base = torch.as_tensor(np.asarray(x0, dtype=np.float32), device=dev)
        self.u0 = torch.clamp((self.x_base[self.v_idx] - self.low) / self.span, 0, 1)
        self.sign = 1.0 if problem.direction == "maximize" else -1.0
        stats = getattr(model, "_stats", None) or {}
        self.y_scale = float(stats.get("y_sigma", 1.0))

    def assemble(self, u_mat):
        """Full raw-unit recipes from normalised tunable values."""
        x = self.x_base.expand(u_mat.shape[0], -1).clone()
        x[:, self.v_idx] = self.low + u_mat * self.span
        return _apply_balance(x, self.problem.constraints, self.idx)

    def violation(self, x):
        """Constraint violation per row."""
        return constraint_violation(x, self.problem.constraints, self.idx, self.bounds_all)

    def feasible(self, u_mat):
        """Rows that reach the target and satisfy every constraint."""
        x = self.assemble(u_mat)
        pred = self.model.predict_tensor(x)
        ok_t = self.sign * (pred - self.problem.target_value) >= -1e-4
        return ok_t & (self.violation(x) <= 1e-6)

    def optimise(self, opts):
        """Adam on many restarts in parallel; returns the final normalised candidates."""
        gen = torch.Generator().manual_seed(opts.seed)
        noise_scale = torch.linspace(0.0, 0.5, opts.n_restarts)[:, None]
        init = self.u0.cpu()[None, :] + torch.randn(opts.n_restarts, len(self.vary), generator=gen) * noise_scale
        u = torch.clamp(init, 0, 1).to(self.model.device).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=opts.lr)
        for _ in range(opts.steps):
            opt.zero_grad()
            x = self.assemble(u)
            pred = self.model.predict_tensor(x)
            shortfall = torch.relu(self.sign * (self.problem.target_value - pred)) / self.y_scale
            change = torch.abs(u - self.u0).sum(1)
            loss = shortfall + opts.l1_weight * change + opts.penalty * self.violation(x)
            loss.sum().backward(inputs=(u,))
            opt.step()
            with torch.no_grad():
                u.clamp_(0, 1)
        return u.detach().clone()

    def sparsify(self, u_fin):
        """Revert features (smallest change first) whenever the candidate stays feasible."""
        n_vary = len(self.vary)
        rows = torch.arange(u_fin.shape[0], device=u_fin.device)
        for _ in range(n_vary):
            delta = torch.abs(u_fin - self.u0)
            delta = torch.where(delta < 1e-6, torch.full_like(delta, float("inf")), delta)
            order = torch.argsort(delta, dim=1)
            for rank in range(n_vary):
                col = order[:, rank]
                trial = u_fin.clone()
                trial[rows, col] = self.u0[col]
                keep = self.feasible(trial) & torch.isfinite(delta[rows, col])
                u_fin = torch.where(keep[:, None], trial, u_fin)
        return u_fin

    def to_frame(self, u_fin, ok_np, n_cf):
        """Feasible candidates as a DataFrame sorted by number of changed features, then change size."""
        x_fin = self.assemble(u_fin)
        pred_fin = self.model.predict_tensor(x_fin)
        norm_change = torch.abs(u_fin - self.u0).sum(1)
        df = pd.DataFrame(x_fin.cpu().numpy()[ok_np].astype(np.float64), columns=list(self.problem.feature_names))
        df["predicted"] = pred_fin.cpu().numpy()[ok_np].astype(np.float64)
        df["delta_norm"] = norm_change.cpu().numpy()[ok_np]
        diff = np.abs(df[self.vary].to_numpy() - self.x0[[self.idx[f] for f in self.vary]])
        df["delta_L1"] = diff.sum(1)
        df["n_changed"] = (diff > 1e-4).sum(1)
        # De-duplicate near-identical recipes: same within 2 % of each feature's process range.
        keys = pd.DataFrame(np.round(u_fin.cpu().numpy()[ok_np] * 50).astype(np.int64))
        # Rank first so each bin retains its lowest-cost feasible recipe.
        ranked = df.sort_values(["n_changed", "delta_norm"])
        keep = ~keys.loc[ranked.index].duplicated()
        return ranked.loc[keep].head(n_cf).reset_index(drop=True)


def optimize_counterfactuals(model, x0, problem, options=None):
    """Search minimal-change recipes that reach ``problem.target_value``.

    Args:
        model: TabularSurrogate (uses ``predict_tensor`` with gradients).
        x0: query recipe, raw units, in ``problem.feature_names`` order.
        problem: :class:`CounterfactualProblem`.
        options: :class:`CounterfactualOptions` (defaults when omitted).

    Returns:
        (DataFrame of feasible candidates sorted by normalised change, stats dict)
    """
    opts = options or CounterfactualOptions()
    if not problem.vary:
        return pd.DataFrame(), {"n_feasible": 0}
    search = _RecipeSearch(model, x0, problem)
    u_fin = search.optimise(opts)
    with torch.no_grad():
        u_fin = search.sparsify(u_fin)
        ok_np = search.feasible(u_fin).cpu().numpy()
        stats = {"n_restarts": opts.n_restarts, "n_feasible": int(ok_np.sum()), "steps": opts.steps}
        if not ok_np.any():
            return pd.DataFrame(), stats
        return search.to_frame(u_fin, ok_np, opts.n_cf), stats
