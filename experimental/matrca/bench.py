# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Benchmark: device-batched MatRCA kernels vs. the CPU reference libraries.

Compares, on the same surrogate and data:
  1. SHAP      – matrca.explain.permutation_shap  vs  shap.PermutationExplainer
  2. PC        – matrca.causal_discovery.pc_torch vs  causallearn PC (fisherz, stable)
  3. Recipes   – matrca.counterfactual (gradient)  vs  dice_ml random search
  4. Throughput of the surrogate forward pass.

Reports wall time, speed-up and agreement. Needs requirements-bench.txt.

    python bench.py --domain domains/rubber_ssbr_silica.yaml --device npu --output bench_out
"""
import argparse
import contextlib
import importlib
import io
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from matrca.causal_discovery import pc_torch
from matrca.config import load_config
from matrca.counterfactual import CounterfactualOptions, CounterfactualProblem, optimize_counterfactuals
from matrca.data import load_dataset
from matrca.device import synchronize
from matrca.domain import load_domain
from matrca.explain import permutation_shap
from matrca.io_utils import ensure_utf8_stdout, quiet_third_party_warnings, setup_console_logging
from matrca.layers import build_background
from matrca.pipeline import build_model

logger = logging.getLogger(__name__)


def timed(device, fn, *args, repeat=1, **kwargs):
    """(result of last call, best wall time over ``repeat`` runs)."""
    best, out = float("inf"), None
    for _ in range(repeat):
        synchronize(device)
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        synchronize(device)
        best = min(best, time.perf_counter() - start)
    return out, best


def bench_shap(model, x_train, x_explain, n_perm, seed):
    """Batched SHAP vs shap.PermutationExplainer."""
    shap = importlib.import_module("shap")
    bg = build_background(x_train, 80, seed)
    (phi, _, rows), t_dev = timed(model.device, permutation_shap, model, x_explain, bg, n_perm=n_perm,
                                  seed=seed, repeat=2)
    d = x_train.shape[1]
    explainer = shap.PermutationExplainer(model.predict, bg, seed=seed)
    start = time.perf_counter()
    ref = explainer(x_explain, max_evals=n_perm * (d + 1)).values
    t_ref = time.perf_counter() - start
    return {"samples": len(x_explain), "features": d, "permutations": n_perm, "model_rows": rows,
            "matrca_s": round(t_dev, 3), "shap_lib_s": round(t_ref, 3), "speedup": round(t_ref / t_dev, 1),
            "pearson_r": round(float(np.corrcoef(phi.ravel(), ref.ravel())[0, 1]), 6),
            "max_abs_diff": round(float(np.abs(phi - ref).max()), 5),
            "top5_same": sorted(np.argsort(-np.abs(phi).mean(0))[:5].tolist())
            == sorted(np.argsort(-np.abs(ref).mean(0))[:5].tolist())}, phi


def _cl_graph(data, alpha):
    pc = importlib.import_module("causallearn.search.ConstraintBased.PC").pc
    fisherz = importlib.import_module("causallearn.utils.cit").fisherz
    cg = pc(data, alpha=alpha, indep_test=fisherz, stable=True, uc_rule=0, uc_priority=2,
            verbose=False, show_progress=False)
    g = cg.G.graph
    adj = g != 0
    arrow = (g == -1) & (g.T == 1)
    arrow |= (g == 1) & (g.T == 1)
    return adj, arrow


def bench_pc(data, device, alpha=0.05, label=""):
    """Batched PC vs causal-learn PC."""
    (adj, arrow, _, stats), t_dev = timed(device, pc_torch, data, alpha, device, repeat=2)
    start = time.perf_counter()
    adj_ref, arrow_ref = _cl_graph(data, alpha)
    t_ref = time.perf_counter() - start
    return {"case": label, "n": int(data.shape[0]), "variables": int(data.shape[1]),
            "ci_tests": int(stats["n_tests"]), "matrca_s": round(t_dev, 3), "causallearn_s": round(t_ref, 3),
            "speedup": round(t_ref / max(t_dev, 1e-9), 1), "skeleton_identical": bool((adj == adj_ref).all()),
            "orientation_identical": bool((arrow == arrow_ref).all())}


def random_dag_data(p, n, density, seed):
    """Linear-Gaussian data from a random DAG (for PC scaling)."""
    rng = np.random.RandomState(seed)
    w = np.triu(rng.randn(p, p) * (rng.rand(p, p) < density), 1)
    x = np.zeros((n, p))
    for j in range(p):
        x[:, j] = x @ w[:, j] + rng.randn(n)
    return x[:, rng.permutation(p)]


def bench_cf(model, domain, frame, x_queries, target_value, vary, seed):
    """Gradient counterfactuals vs DiCE random search on several query recipes."""
    dice_ml = importlib.import_module("dice_ml")
    names = domain.feature_names
    tun = domain.tunable_bounds()
    bounds = {f: tun[f] for f in vary}
    b_all = {f.name: tuple(f.bounds) for f in domain.features if f.bounds}
    ours, t_dev = [], 0.0
    problem = CounterfactualProblem(names, vary, bounds, target_value, domain.target.direction,
                                    domain.constraints, b_all)
    options = CounterfactualOptions(n_cf=3, seed=seed)
    for xq in x_queries:
        (cf, _), t = timed(model.device, optimize_counterfactuals, model, xq, problem, options)
        t_dev += t
        ours.append(cf)
    data = dice_ml.Data(dataframe=frame[names + [domain.target.name]], continuous_features=names,
                        outcome_name=domain.target.name)
    dice = dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn", model_type="regressor"),
                        method="random")
    sign = 1 if domain.target.direction == "maximize" else -1
    rng_hi = target_value + sign * 1e6
    ref, t_ref = [], 0.0
    for xq in x_queries:
        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                res = dice.generate_counterfactuals(
                    pd.DataFrame([xq], columns=names), total_CFs=3,
                    desired_range=sorted([target_value, rng_hi]), features_to_vary=vary,
                    permitted_range={f: list(bounds[f]) for f in vary}, random_seed=seed)
            cf = res.cf_examples_list[0].final_cfs_df
        except (ValueError, KeyError, RuntimeError, UserWarning):
            cf = None
        t_ref += time.perf_counter() - start
        ref.append(cf)

    def summarise(cfs, xqs, with_constraints):
        found, l1, changed, cons = 0, [], [], []
        idx = [names.index(f) for f in vary]
        for cf, xq in zip(cfs, xqs):
            if cf is None or len(cf) == 0:
                continue
            found += 1
            vals = cf[vary].to_numpy(dtype=float)
            delta = np.abs(vals - np.asarray(xq)[idx])
            l1.append(float(delta.sum(1).min()))
            changed.append(float((delta > 1e-4).sum(1).min()))
            if with_constraints:
                cons.append(_constraints_ok(domain, cf))
        return {"queries_solved": f"{found}/{len(xqs)}",
                "mean_min_L1": round(float(np.mean(l1)), 4) if l1 else None,
                "mean_min_features_changed": round(float(np.mean(changed)), 2) if changed else None,
                "constraints_satisfied": f"{sum(cons)}/{len(cons)}" if with_constraints and cons else None}
    return {"queries": len(x_queries), "vary": vary, "target": round(target_value, 3),
            "matrca_s": round(t_dev, 3), "dice_s": round(t_ref, 3), "speedup": round(t_ref / max(t_dev, 1e-9), 1),
            "matrca": summarise(ours, x_queries, True), "dice": summarise(ref, x_queries, True)}


def _constraints_ok(domain, cf):
    for con in domain.constraints:
        if con.type == "ratio":
            r = cf[con.numerator].astype(float) / cf[con.denominator].astype(float)
            too_low = con.min is not None and (r < con.min - 1e-6).any()
            too_high = con.max is not None and (r > con.max + 1e-6).any()
            if too_low or too_high:
                return False
        if con.type == "sum":
            if (np.abs(cf[con.features].astype(float).sum(1) - con.total) > con.tol).any():
                return False
    return True


def bench_throughput(model, x_train, rows=1_000_000):
    """Surrogate forward throughput (rows/s) on one large batch."""
    reps = int(np.ceil(rows / len(x_train)))
    x = torch.as_tensor(np.tile(x_train, (reps, 1))[:rows], dtype=torch.float32, device=model.device)
    _, t = timed(model.device, model.predict_batched, x, repeat=3)
    return {"rows": rows, "seconds": round(t, 4), "rows_per_s": int(rows / t)}


def parse_args(argv=None):
    """CLI arguments."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "npu", "cuda", "cpu"])
    ap.add_argument("--output", default="bench_out")
    ap.add_argument("--permutations", type=int, default=128)
    ap.add_argument("--pc-scale", default="30x5000,50x5000", help="extra PC cases: variables x samples, ...")
    ap.add_argument("--quick", action="store_true", help="small sizes for CI")
    return ap.parse_args(argv)


def main(argv=None):
    """Run all benchmarks and save bench_results.json."""
    ensure_utf8_stdout()
    setup_console_logging()
    quiet_third_party_warnings()
    args = parse_args(argv)
    os.makedirs(args.output, exist_ok=True)

    domain = load_domain(args.domain)
    cfg = load_config(overrides={"model": {"device": args.device}})
    ds, _ = load_dataset(domain, args.data)
    x_all, y = ds.x, ds.y
    model = build_model(domain, ds, cfg.model, 42).fit(x_all, y)
    logger.info(f"device={model.device}  domain={domain.name}  rows={len(y)}  features={x_all.shape[1]}")
    preds = model.predict(x_all)
    sign = 1 if domain.target.direction == "maximize" else -1
    worst = np.argsort(sign * preds)[: (2 if args.quick else 5)]

    results = {"device": str(model.device), "domain": domain.name}
    shap_res, phi = bench_shap(model, x_all, x_all[worst[:3]], 16 if args.quick else args.permutations, 42)
    results["shap"] = shap_res
    logger.info("SHAP: %s", shap_res)

    cont = ds.frame[domain.continuous + [domain.target.name]].to_numpy(dtype=float)
    pcs = [bench_pc(cont, model.device, label=f"{domain.name} (all continuous + target)")]
    scales = [] if args.quick else [s for s in args.pc_scale.split(",") if s]
    for k, spec in enumerate(scales):
        p, n = (int(v) for v in spec.lower().split("x"))
        pcs.append(bench_pc(random_dag_data(p, n, 3.0 / p, 100 + k), model.device,
                            label=f"random DAG p={p} n={n}"))
    results["pc"] = pcs
    for row in pcs:
        logger.info("PC: %s", row)

    importance = dict(zip(domain.feature_names, np.abs(phi).mean(0)))
    tunable = sorted(domain.tunable_bounds(), key=lambda f: -importance.get(f, 0.0))[:4]
    target_value = float(preds.mean()) - sign * 0.5
    cf_res = bench_cf(model, domain, ds.frame, x_all[worst], target_value, tunable, 42)
    results["counterfactual"] = cf_res
    logger.info("CF: %s", cf_res)
    tp_res = bench_throughput(model, x_all, 100_000 if args.quick else 1_000_000)
    results["throughput"] = tp_res
    logger.info("Throughput: %s", tp_res)
    with open(os.path.join(args.output, "bench_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    logger.info(f"saved {os.path.join(args.output, 'bench_results.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
