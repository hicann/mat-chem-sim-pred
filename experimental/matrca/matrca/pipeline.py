# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""End-to-end pipeline: data → surrogate → Layer 1 → Layer 2 → Layer 3 → report."""
import json
import logging
import os
import random
import time

import numpy as np
import torch

from .data import load_dataset
from .device import synchronize
from .export import export_reports
from .io_utils import OutputWriter
from .layers import run_layer1, run_layer2, run_layer3
from .model import TabularSurrogate
from .report import build_report
from .validation import check_data, findings_frame, print_findings, raise_on_errors

logger = logging.getLogger(__name__)


EXPECTED_OUTPUTS = [
    "data.csv", "data_quality.csv", "model.pt", "shap_values.csv", "shap_importance.csv", "shap_stability.csv",
    "interactions.csv", "causal_adjacency.csv", "causal_edges.csv", "ate_results.csv",
    "counterfactuals.csv", "rca_result.csv", "run_summary.json",
]


def set_seed(seed):
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(domain, dataset, mcfg, seed):
    """Construct the surrogate from the run config."""
    lr = mcfg.lr if mcfg.lr is not None else (3e-3 if mcfg.arch == "ft_transformer" else 1e-3)
    model = TabularSurrogate(
        domain.feature_names, dataset.cardinalities(), arch=mcfg.arch, hidden=mcfg.hidden,
        d_token=mcfg.d_token, n_layers=mcfg.n_layers, n_heads=mcfg.n_heads, dropout=mcfg.dropout,
        lr=lr, weight_decay=mcfg.weight_decay, max_epochs=mcfg.max_epochs, patience=mcfg.patience,
        val_fraction=mcfg.val_fraction, batch_size=mcfg.batch_size, device=mcfg.device, seed=seed)
    model.categories = dataset.categories
    return model


def select_anomalies(preds, direction, cfg):
    """Mask of samples predicted to be worse than usual (direction-aware)."""
    sign = 1.0 if direction == "maximize" else -1.0
    score = sign * preds                       # higher score = better
    thresh = score.mean() - cfg.sigma * score.std()
    mask = score < thresh
    if mask.sum() == 0:
        mask = score <= np.percentile(score, cfg.fallback_percentile)
    return mask


class _Timer:
    def __init__(self, device):
        self.device, self.times = device, {}

    def run(self, name, fn, *args, **kwargs):
        synchronize(self.device)
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        synchronize(self.device)
        self.times[name] = round(time.perf_counter() - start, 3)
        return out


def _load_checked_data(domain, cfg, writer):
    """Load the dataset, save it with its data-quality findings, stop on errors when configured."""
    dataset, source = load_dataset(domain, cfg.data.path, cfg.data.n_synthetic, cfg.seed)
    writer.save(dataset.raw, "data.csv", f"(source: {source})", index=False)
    findings = check_data(domain, dataset.raw, cfg.data.collinear_threshold, cfg.data.min_rows_per_feature)
    quality = findings_frame(findings)
    writer.save(quality, "data_quality.csv", "(data-quality findings)", index=False)
    print_findings(findings)
    if cfg.data.stop_on_quality_errors:
        raise_on_errors(findings)
    logger.info(f"  domain={domain.name}  rows={len(dataset.raw)}  features={len(domain.feature_names)}  "
                f"target={domain.target.name} ({domain.target.direction})")
    return dataset, source, quality


def _train_surrogate(model, timer, data, split, writer):
    """Fit on the train split, evaluate on the test split, save model.pt; returns (test preds, R², MAE)."""
    x_all, y = data
    train_idx, test_idx = split
    timer.run("train", model.fit, x_all[train_idx], y[train_idx])
    preds = model.predict(x_all[test_idx])
    r2 = model.score(x_all[test_idx], y[test_idx])
    mae = float(np.abs(preds - y[test_idx]).mean())
    model.save(writer.path("model.pt"))
    return preds, r2, mae


def run_pipeline(domain, cfg):
    """Run the full analysis; returns a dict with every layer's results and metrics."""
    t0 = time.perf_counter()
    set_seed(cfg.seed)
    writer = OutputWriter(cfg.output_dir)
    dataset, source, quality = _load_checked_data(domain, cfg, writer)
    x_all, y = dataset.x, dataset.y
    perm = np.random.RandomState(cfg.seed).permutation(len(y))
    n_test = max(1, int(round(len(y) * cfg.data.test_size)))
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    model = build_model(domain, dataset, cfg.model, cfg.seed)
    timer = _Timer(model.device)
    preds, r2, mae = _train_surrogate(model, timer, (x_all, y), (train_idx, test_idx), writer)
    logger.info(f"  surrogate {cfg.model.arch} on {model.device}: R²={r2:.4f} MAE={mae:.3f}")

    mask = select_anomalies(preds, domain.target.direction, cfg.anomaly)
    anom_rows = test_idx[mask]
    x_anom = x_all[anom_rows]
    x_query = x_anom[0]
    query_pred = float(model.predict(x_query)[0])
    baseline = float(preds.mean())
    logger.info(f"  anomalies={int(mask.sum())}  query row={int(anom_rows[0])}  "
                f"pred={query_pred:.3f}  baseline={baseline:.3f}")

    l1 = timer.run("layer1_shap", run_layer1, model, domain, x_all[train_idx], x_anom, anom_rows,
                   cfg.explain, writer, cfg.seed)
    l2 = timer.run("layer2_pc", run_layer2, domain, dataset.frame, l1, cfg.causal, writer, model.device)
    l3 = timer.run("layer3_intervention", run_layer3, model, domain, dataset.frame, x_query, baseline,
                   l2, cfg.intervention, writer, cfg.seed)
    report = build_report(domain, x_query, x_all[train_idx], l1, l2, l3, cfg.report, cfg.explain, writer)

    metrics = {
        "domain": domain.name, "source": source, "arch": cfg.model.arch, "device": str(model.device),
        "r2": float(r2), "mae": mae, "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "n_anomalies": int(mask.sum()), "query_row": int(anom_rows[0]), "query_pred": query_pred,
        "baseline": baseline, "quality_errors": int((quality["severity"] == "error").sum()),
        "quality_warnings": int((quality["severity"] == "warning").sum()),
        "shap_model_evaluations": int(l1["n_model_rows"]), "pc_ci_tests": int(l2["n_tests"]),
        "cf_feasible": int(l3["cf_stats"]["n_feasible"]), "stage_seconds": timer.times,
        "total_seconds": round(time.perf_counter() - t0, 3),
    }
    with open(writer.path("run_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"metrics": metrics, "config": cfg.to_dict()}, fh, ensure_ascii=False, indent=2)
    result = {"model": model, "metrics": metrics, "layer1": l1, "layer2": l2, "layer3": l3,
              "report": report, "output_dir": writer.out_dir, "dataset": dataset, "x_query": x_query,
              "quality": quality}
    export_reports(domain, result, writer.out_dir, cfg.report.formats)
    logger.info(f"\n  stage seconds: {timer.times}  total={metrics['total_seconds']}s  → {writer.out_dir}")
    return result


def missing_outputs(out_dir):
    """Expected output files that are absent."""
    return [f for f in EXPECTED_OUTPUTS if not os.path.exists(os.path.join(out_dir, f))]
