# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Causal effect estimation on the observed data (CPU statistics libraries).

* ATE by back-door linear adjustment (DoWhy) + placebo-treatment refutation.
* Heterogeneous effect summary by double machine learning (EconML LinearDML).
"""
import importlib
import logging

import networkx as nx
import numpy as np
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)

# Failures of the optional statistics back-ends that trigger the fallback path.
_ESTIMATION_ERRORS = (ImportError, ValueError, KeyError, TypeError, RuntimeError, AttributeError, IndexError,
                      ZeroDivisionError)


def estimate_ate(df, treatment, outcome, backdoor, n_refutation=20, refute_ratio=0.3, seed=42):
    """Back-door ATE with placebo refutation.

    Returns:
        dict: ATE, ci_lower, ci_upper, placebo_effect, placebo_p_value,
        refutation_passed (bool, or None when DoWhy failed and OLS was used), method.
    """
    try:
        causal_model_cls = importlib.import_module("dowhy").CausalModel
        graph = nx.DiGraph()
        graph.add_node(treatment)
        graph.add_edges_from([(b, treatment) for b in backdoor] + [(treatment, outcome)]
                             + [(b, outcome) for b in backdoor])
        cols = [treatment, outcome] + list(backdoor)
        model = causal_model_cls(data=df[cols], treatment=treatment, outcome=outcome, graph=graph)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        est = model.estimate_effect(estimand, method_name="backdoor.linear_regression",
                                    confidence_intervals=True)
        ref = model.refute_estimate(estimand, est, method_name="placebo_treatment_refuter",
                                    placebo_type="permute", num_simulations=n_refutation, random_seed=seed)
        ci = np.asarray(est.get_confidence_intervals(), dtype=float).ravel()
        ate, placebo = float(est.value), float(ref.new_effect)
        p_value = None
        raw_p = ref.refutation_result.get("p_value") if isinstance(ref.refutation_result, dict) else None
        if raw_p is not None:
            p_value = float(raw_p)
        return {"ATE": ate, "ci_lower": float(ci[0]), "ci_upper": float(ci[-1]),
                "placebo_effect": placebo, "placebo_p_value": p_value,
                "refutation_passed": bool(abs(placebo) < abs(ate) * refute_ratio),
                "method": "dowhy.backdoor.linear_regression"}
    except _ESTIMATION_ERRORS as exc:
        logger.warning(f"  [warn] DoWhy failed, OLS fallback: {type(exc).__name__}: {exc}")
        cols = [treatment] + list(backdoor)
        coef = LinearRegression().fit(df[cols], df[outcome]).coef_[0]
        return {"ATE": float(coef), "ci_lower": None, "ci_upper": None, "placebo_effect": None,
                "placebo_p_value": None, "refutation_passed": None, "method": "ols_fallback"}


def estimate_cate(df, treatment, outcome, covariates, seed=42):
    """Double-ML CATE summary (mean / std / mean 95 % interval) for one treatment."""
    try:
        linear_dml_cls = importlib.import_module("econml.dml").LinearDML
        x_cov = df[covariates].to_numpy(dtype=float)
        dml = linear_dml_cls(cv=3, random_state=seed)
        dml.fit(df[outcome].to_numpy(dtype=float), df[treatment].to_numpy(dtype=float), X=x_cov)
        eff = dml.effect(x_cov)
        lower, upper = dml.effect_interval(x_cov, alpha=0.05)
        return {"treatment": treatment, "mean": float(eff.mean()), "std": float(eff.std()),
                "ci_lower": float(lower.mean()), "ci_upper": float(upper.mean())}
    except _ESTIMATION_ERRORS as exc:
        logger.warning(f"  [warn] CATE failed: {type(exc).__name__}: {exc}")
        return {"treatment": treatment, "error": str(exc)}
