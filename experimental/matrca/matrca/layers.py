# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""The three analysis layers, wired to the device kernels and the domain pack."""
import logging

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin

from .causal_discovery import edges_from_cpdag, pc_torch
from .counterfactual import CounterfactualOptions, CounterfactualProblem, optimize_counterfactuals
from .effects import estimate_ate, estimate_cate
from .explain import h_statistics, permutation_shap, shap_stability

logger = logging.getLogger(__name__)


def banner(title):
    """Print a section banner."""
    bar = "█" * 62
    logger.info("\n%s\n  %s\n%s", bar, title, bar)


def stability_mark(cv, cfg):
    """(mark, label) for a CV value."""
    if cv < cfg.cv_stable:
        return "✓", "stable"
    if cv < cfg.cv_unstable:
        return "△", "medium"
    return "✗", "unstable"


def build_background(x_train, n, seed):
    """KMeans centres snapped to real training rows."""
    k = max(1, min(n, len(x_train)))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(x_train)
    return x_train[np.unique(pairwise_distances_argmin(km.cluster_centers_, x_train))]


# ── Layer 1 ─────────────────────────────────────────────────────────────
def run_layer1(model, domain, x_train, x_anom, anom_index, cfg, writer, seed):
    """Device-batched SHAP attribution, stability and interaction screening."""
    banner("LAYER 1: attribution — device-batched permutation SHAP")
    names = domain.feature_names
    background = build_background(x_train, cfg.n_background, seed)
    phi, base, n_rows = permutation_shap(model, x_anom, background, n_perm=cfg.n_permutations, seed=seed)
    logger.info(f"  background={len(background)}  permutations={cfg.n_permutations}  "
                f"samples={len(x_anom)}  surrogate evaluations={n_rows:,}")
    imp = pd.Series(np.abs(phi).mean(0), index=names).sort_values(ascending=False)
    for rank, (feat, val) in enumerate(imp.head(10).items(), 1):
        logger.info(f"  {rank:<3} {feat:<26} mean|SHAP|={val:.4f}")

    df_shap = pd.DataFrame(phi, columns=names, index=anom_index)
    df_shap.index.name = "sample_idx"
    df_shap["predicted"] = model.predict(x_anom)
    df_shap["baseline"] = base
    writer.save(df_shap, "shap_values.csv", "(SHAP value per anomalous sample × feature)")
    df_imp = imp.reset_index()
    df_imp.columns = ["feature", "importance_mean_abs_shap"]
    df_imp.insert(0, "rank", range(1, len(df_imp) + 1))
    writer.save(df_imp, "shap_importance.csv", "(global ranking)", index=False)

    cont_set = set(domain.continuous)
    scales = np.array([x_train[:, i].std() if n in cont_set else 0.0 for i, n in enumerate(names)])
    cv, _ = shap_stability(model, x_anom[0], background, scales, n_runs=cfg.stability_runs,
                           perturb_std=cfg.perturb_std, n_perm=cfg.stability_permutations, seed=seed)
    cv_dict = dict(zip(names, cv.astype(float)))
    rows = [{"feature": f, "CV": round(cv_dict[f], 4), "stability": stability_mark(cv_dict[f], cfg)[1]}
            for f in imp.index]
    writer.save(pd.DataFrame(rows), "shap_stability.csv", "(bootstrap CV of SHAP, sample #0)", index=False)

    top = imp.head(cfg.h_top_k).index.tolist()
    pairs = [(names.index(a), names.index(b)) for i, a in enumerate(top) for b in top[i + 1:]]
    h_vals = h_statistics(model, x_train, pairs, n_grid=cfg.h_grid, seed=seed) if pairs else []
    inter = sorted([(names[j], names[k], h) for (j, k), h in zip(pairs, h_vals) if h > cfg.h_threshold],
                   key=lambda t: -t[2])
    writer.save(pd.DataFrame([(names[j], names[k], h) for (j, k), h in zip(pairs, h_vals)],
                             columns=["feature_a", "feature_b", "H2"]), "interactions.csv",
                "(Friedman H² of top features)", index=False)
    logger.info(f"  significant interactions (H²>{cfg.h_threshold}): {[(a, b, round(h, 3)) for a, b, h in inter]}")
    return {"shap_values": phi, "base_value": base, "global_importance": imp, "cv_dict": cv_dict,
            "interactions": inter, "ranked_continuous": [f for f in imp.index if f in cont_set],
            "n_model_rows": n_rows}


# ── Layer 2 ─────────────────────────────────────────────────────────────
def apply_domain_knowledge(domain, pc_edges, nodes):
    """Combine PC output with tier order, forbidden and required edges → DiGraph + edge records."""
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)
    records = []
    for src, dst, kind in pc_edges:
        label = f"{kind}(PC)"
        if kind != "directed":
            # Undirected / bidirected: use the causal order if it decides the direction.
            if domain.is_forbidden(src, dst) and not domain.is_forbidden(dst, src):
                src, dst, label = dst, src, label + "+oriented_by_tiers"
        elif domain.is_forbidden(src, dst):
            if domain.is_forbidden(dst, src):
                records.append({"source": src, "target": dst, "type": label + "+removed_forbidden",
                                "source_label": "data"})
                continue
            src, dst, label = dst, src, label + "+reversed_by_tiers"
        dag.add_edge(src, dst)
        records.append({"source": src, "target": dst, "type": label, "source_label": "data"})
    for src, dst in [e[:2] for e in domain.forbidden_edges]:
        if dag.has_edge(src, dst):
            dag.remove_edge(src, dst)
            records.append({"source": src, "target": dst, "type": "removed(expert_forbidden)",
                            "source_label": "expert"})
    for edge in domain.required_edges:
        src, dst = edge[0], edge[1]
        reason = edge[2] if len(edge) > 2 else "expert"
        if src not in dag or dst not in dag or dag.has_edge(src, dst):
            continue
        if dag.has_edge(dst, src):
            dag.remove_edge(dst, src)
            records.append({"source": dst, "target": src, "type": "removed(contradicts_expert)",
                            "source_label": "expert"})
        dag.add_edge(src, dst)
        records.append({"source": src, "target": dst, "type": "directed(expert)", "source_label": reason})
    return dag, records


def causal_score(dag, feat, target):
    """Return the paths to the target, the S3 score and whether the edge is direct.

    S3 is 1.0 for a direct edge, 0.8 for an indirect path and 0.2 when there is no path.
    """
    if feat not in dag or target not in dag:
        return [], 0.2, False
    paths = list(nx.all_simple_paths(dag, feat, target))
    direct = dag.has_edge(feat, target)
    return paths, (1.0 if direct else (0.8 if paths else 0.2)), direct


def run_layer2(domain, frame, l1, cfg, writer, device):
    """Device-batched stable PC on the SHAP-selected continuous features + domain priors."""
    banner("LAYER 2: causal discovery — device-batched stable PC")
    target = domain.target.name
    selected = l1["ranked_continuous"][:cfg.top_n]
    nodes = selected + [target]
    data = frame[nodes].dropna().to_numpy(dtype=float)
    alpha = cfg.alpha if len(data) >= cfg.min_samples else min(cfg.alpha * 2, 0.10)
    adj, arrow, _, stats = pc_torch(data, alpha=alpha, device=device, max_depth=cfg.max_depth)
    pc_edges = edges_from_cpdag(adj, arrow, nodes)
    logger.info(f"  variables={len(nodes)}  n={len(data)}  alpha={alpha}  CI tests={stats['n_tests']}  "
                f"PC edges={len(pc_edges)}")
    dag, records = apply_domain_knowledge(domain, pc_edges, nodes)
    info = {}
    for feat in selected:
        paths, s3, direct = causal_score(dag, feat, target)
        info[feat] = {"paths": paths, "s3": s3, "direct": direct}
        logger.info(f"  {feat:<26} S3={s3:.1f}  {' → '.join(paths[0]) if paths else 'no path'}")
    writer.save(pd.DataFrame(nx.to_numpy_array(dag, nodelist=nodes, dtype=int), index=nodes, columns=nodes),
                "causal_adjacency.csv", "(row → column)")
    writer.save(pd.DataFrame(records, columns=["source", "target", "type", "source_label"]),
                "causal_edges.csv", "(PC / tier / expert provenance)", index=False)
    return {"dag": dag, "causal_info": info, "selected": selected, "n_tests": stats["n_tests"], "alpha": alpha}


# ── Layer 3 ─────────────────────────────────────────────────────────────
def select_vary(treatments, selected, tunable, max_vary):
    """Tunable features: causal ∩ tunable (SHAP order) → SHAP ∩ tunable → all tunable."""
    primary = [f for f in selected if f in treatments and f in tunable]
    if primary:
        return primary[:max_vary], "causal_tunable"
    secondary = [f for f in selected if f in tunable]
    if secondary:
        return secondary[:max_vary], "shap_tunable"
    return list(tunable)[:max_vary], "all_tunable"


def run_layer3(model, domain, frame, x_query, baseline, l2, cfg, writer, seed):
    """ATE/CATE on data for causally linked features + gradient counterfactuals on the device."""
    banner("LAYER 3: intervention — DoWhy/EconML effects + device gradient counterfactuals")
    target = domain.target.name
    info, selected = l2["causal_info"], l2["selected"]
    treatments = [f for f in selected if info.get(f, {}).get("paths")]
    rows = []
    for treat in treatments:
        backdoor = [f for f in selected[:cfg.backdoor_pool] if f != treat][:cfg.max_backdoor]
        res = estimate_ate(frame, treat, target, backdoor, cfg.n_refutation, cfg.refute_ratio, seed)
        flag = {True: "refute ✓", False: "refute ✗", None: "refute n/a"}[res["refutation_passed"]]
        logger.info(f"  {treat:<24} ATE={res['ATE']:+.4f} {domain.target.unit}/unit  {flag}")
        rows.append({"feature": treat, **{k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()},
                     "backdoor_vars": ";".join(backdoor)})
    cols = ["feature", "ATE", "ci_lower", "ci_upper", "placebo_effect", "placebo_p_value",
            "refutation_passed", "method", "backdoor_vars"]
    ate = pd.DataFrame(rows, columns=cols).set_index("feature")
    writer.save(ate, "ate_results.csv", "(back-door ATE + placebo refutation)")

    cate = {}
    if treatments:
        covs = [f for f in selected if f != treatments[0]][:cfg.cate_covariates]
        cate = estimate_cate(frame, treatments[0], target, covs, seed)
        writer.save(pd.DataFrame([cate]), "cate_result.csv", "(DML heterogeneous effect)", index=False)

    maximize = domain.target.direction == "maximize"
    if cfg.target_value is not None:
        target_value = float(cfg.target_value)
    else:
        target_value = baseline - cfg.target_tolerance if maximize else baseline + cfg.target_tolerance
    tunable = domain.tunable_bounds()
    vary, mode = select_vary(treatments, selected, tunable, cfg.max_vary)
    bounds_all = {f.name: tuple(f.bounds) for f in domain.features if f.bounds}
    problem = CounterfactualProblem(domain.feature_names, vary, {f: tunable.get(f) for f in vary}, target_value,
                                    domain.target.direction, domain.constraints, bounds_all)
    options = CounterfactualOptions(n_cf=cfg.n_counterfactuals, n_restarts=cfg.cf_restarts, steps=cfg.cf_steps,
                                    lr=cfg.cf_lr, l1_weight=cfg.cf_l1_weight, seed=seed)
    cf, stats = optimize_counterfactuals(model, x_query, problem, options)
    sign = "≥" if maximize else "≤"
    logger.info(f"  counterfactual target {target} {sign} {target_value:.3f}; tunable ({mode}): {vary}; "
                f"feasible {stats['n_feasible']}/{cfg.cf_restarts}")
    if len(cf):
        logger.info("  %s", cf[vary + ["predicted", "delta_L1", "n_changed"]].to_string().replace("\n", "\n  "))
    else:
        logger.info("  no feasible recipe found; relax bounds or the target")
    writer.save(cf, "counterfactuals.csv", "(minimal-change recipes reaching the target)")
    return {"ate_table": ate, "cate": cate, "counterfactuals": cf, "treatments": treatments,
            "vary": vary, "vary_mode": mode, "target_value": target_value, "cf_stats": stats}
