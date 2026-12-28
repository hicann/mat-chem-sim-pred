# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Composite confidence, historical validation rate and the final root-cause report."""
import logging
import os

import numpy as np
import pandas as pd

from .layers import stability_mark

logger = logging.getLogger(__name__)


PSEUDO_COUNT = 2.0


def load_history_rates(path, prior=0.5):
    """Per-feature validation rate from past cases: CSV ``feature,validated`` (1 confirmed / 0 rejected).

    Lines starting with ``#`` (e.g. a license header) are ignored.

    Smoothed with a Beta prior of weight 2: ``(k + 2·prior) / (n + 2)``.

    Returns:
        {feature: (rate, n_cases)}; empty when ``path`` is falsy.
    """
    if not path:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError(f"history_file not found: {path}")
    hist = pd.read_csv(path, encoding="utf-8-sig", comment="#")
    missing = {"feature", "validated"} - set(hist.columns)
    if missing:
        raise ValueError(f"history_file needs columns feature, validated; missing {sorted(missing)}")
    hist["validated"] = pd.to_numeric(hist["validated"], errors="raise").clip(0, 1)
    out = {}
    for feat, grp in hist.dropna(subset=["validated"]).groupby("feature"):
        k, n = float(grp["validated"].sum()), float(len(grp))
        out[str(feat)] = ((k + PSEUDO_COUNT * prior) / (n + PSEUDO_COUNT), int(n))
    return out


def confidence(cv, z, s3, h_rate, rcfg, ecfg):
    """w1·stability + w2·deviation + w3·causal consistency + w4·history, in [0, 1]."""
    if cv < ecfg.cv_stable:
        s1 = 1.0
    else:
        span = max(ecfg.cv_unstable - ecfg.cv_stable, 1e-10)
        s1 = float(np.clip((ecfg.cv_unstable - cv) / span, 0.0, 1.0))
    s2 = min(1.0, abs(z) / 3.0)
    return round(float(rcfg.w_stability * s1 + rcfg.w_deviation * s2 + rcfg.w_causal * s3
                       + rcfg.w_history * h_rate), 3)


def build_report(domain, x_query, x_train, l1, l2, l3, rcfg, ecfg, writer):
    """Rank the top-k SHAP contributors of the query sample and save rca_result.csv."""
    names = domain.feature_names
    sv = l1["shap_values"][0]
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-10
    z_all = (np.asarray(x_query, dtype=float) - mu) / sd
    history = load_history_rates(rcfg.history_file, rcfg.history_prior)
    ate = l3["ate_table"]
    rows = []
    bar = "═" * 70
    logger.info("\n%s\n  ROOT-CAUSE REPORT\n%s", bar, bar)
    for rank, i in enumerate(np.argsort(-np.abs(sv))[:rcfg.top_k], 1):
        feat = names[i]
        spec = domain.feature(feat)
        cv = float(l1["cv_dict"].get(feat, 0.0))
        z = float(z_all[i]) if spec.type == "continuous" else 0.0
        s3 = float(l2["causal_info"].get(feat, {}).get("s3", 0.5))
        h_rate, n_cases = history.get(feat, (rcfg.history_prior, 0))
        conf = confidence(cv, z, s3, h_rate, rcfg, ecfg)
        rows.append({
            "rank": rank, "feature": feat, "feature_type": spec.type, "tier": spec.tier, "unit": spec.unit,
            "SHAP": round(float(sv[i]), 4), "z_score": round(z, 3),
            "stability": stability_mark(cv, ecfg)[0], "CV": round(cv, 4), "causal_s3": s3,
            "history_rate": round(float(h_rate), 3), "history_cases": n_cases,
            "ATE": float(ate.loc[feat, "ATE"]) if feat in ate.index else None,
            "refutation_passed": ate.loc[feat, "refutation_passed"] if feat in ate.index else None,
            "tunable": spec.tunable, "confidence": conf,
        })
        logger.info(f"  {rank:<3} {feat:<26} SHAP={sv[i]:+.4f} z={z:+.2f} {stability_mark(cv, ecfg)[0]} "
                    f"S3={s3:.1f} H={h_rate:.2f} conf={conf:.3f}")
    report = pd.DataFrame(rows).set_index("rank")
    writer.save(report, "rca_result.csv", "(final root-cause ranking)")
    return report
