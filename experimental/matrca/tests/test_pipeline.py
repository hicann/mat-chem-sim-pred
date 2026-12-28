# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Domain packs, configuration, reporting and end-to-end runs."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

import infer
import run_rca
from matrca.config import RunConfig, fast_overrides, load_config
from matrca.data import load_dataset
from matrca.domain import domain_from_dict, load_domain
from matrca.layers import apply_domain_knowledge
from matrca.pipeline import missing_outputs, run_pipeline
from matrca.report import confidence, load_history_rates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUBBER = os.path.join(ROOT, "domains", "rubber_ssbr_silica.yaml")
ALLOY = os.path.join(ROOT, "domains", "aluminium_7xxx.yaml")


def fast_cfg(out, **extra):
    ov = fast_overrides()
    ov["output_dir"] = str(out)
    ov.setdefault("model", {})["device"] = "cpu"
    for key, val in extra.items():
        ov.setdefault(key, {}).update(val)
    return load_config(None, ov)


def test_bundled_domains_load():
    rubber, alloy = load_domain(RUBBER), load_domain(ALLOY)
    assert rubber.target.name == "Tensile" and len(rubber.features) == 20
    assert alloy.constraints[0].balance == "Al"
    assert alloy.is_forbidden("aging_temp", "Zn")          # process cannot cause composition
    assert alloy.is_forbidden("yield_strength", "Zn")      # target is a sink
    assert not alloy.is_forbidden("Zn", "aging_temp")


@pytest.mark.parametrize("bad, msg", [
    ({"features": [{"name": "a", "tunable": True}]}, "bounds"),
    ({"features": [{"name": "a"}, {"name": "a"}]}, "Duplicate"),
    ({"required_edges": [["a", "nope"]]}, "unknown"),
    ({"target": {"name": "t", "direction": "up"}}, "direction"),
])
def test_domain_validation(bad, msg):
    raw = {"name": "x", "target": {"name": "t"}, "features": [{"name": "a"}]}
    raw.update(bad)
    with pytest.raises(ValueError, match=msg):
        domain_from_dict(raw)


def test_data_validation_and_categories(tmp_path):
    dom = load_domain(ALLOY)
    ds, _ = load_dataset(dom)
    assert ds.categories["quench_medium"] == ["air", "polymer", "water"]
    np.testing.assert_allclose(ds.raw[["Zn", "Mg", "Cu", "Zr", "Fe", "Si", "Al"]].sum(1), 100.0)
    bad = ds.raw.drop(columns=["Zn"])
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_dataset(dom, path)


def test_apply_domain_knowledge():
    dom = load_domain(ALLOY)
    nodes = ["Zn", "aging_temp", "Cu", "yield_strength"]
    pc_edges = [("yield_strength", "Zn", "directed"),          # reversed: target is sink
                ("aging_temp", "Cu", "undirected"),            # oriented by tiers: Cu → aging_temp
                ("Cu", "aging_temp", "directed")]
    dag, records = apply_domain_knowledge(dom, pc_edges, nodes)
    assert dag.has_edge("Zn", "yield_strength") and not dag.has_edge("yield_strength", "Zn")
    assert dag.has_edge("Cu", "aging_temp") and not dag.has_edge("aging_temp", "Cu")
    assert dag.has_edge("aging_temp", "yield_strength")       # required expert edge
    assert any("reversed_by_tiers" in r["type"] for r in records)


def test_history_ignores_missing_verdicts(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("feature,validated\nS,1\nS,\nNS,\n", encoding="utf-8")
    rates = load_history_rates(str(path))
    assert rates["S"] == pytest.approx((2 / 3, 1))
    assert "NS" not in rates


def test_confidence_and_history(tmp_path):
    cfg = RunConfig()
    assert confidence(0.05, -1.211, 1.0, 0.5, cfg.report, cfg.explain) == round(
        0.30 + 0.25 * 1.211 / 3 + 0.25 + 0.10, 3)
    path = tmp_path / "h.csv"
    pd.DataFrame({"feature": ["S", "S", "S", "NS"], "validated": [1, 1, 0, 0]}).to_csv(path, index=False)
    rates = load_history_rates(str(path))
    assert rates["S"] == pytest.approx((0.6, 3)) and rates["NS"] == pytest.approx((1 / 3, 1))


def test_default_config_yaml_matches_code():
    assert load_config(os.path.join(ROOT, "configs", "default.yaml")).to_dict() == RunConfig().to_dict()
    with pytest.raises(KeyError):
        load_config(overrides={"explain": {"nonsense": 1}})


@pytest.mark.parametrize("domain_path", [RUBBER, ALLOY])
def test_full_pipeline(tmp_path, domain_path):
    dom = load_domain(domain_path)
    res = run_pipeline(dom, fast_cfg(tmp_path))
    assert missing_outputs(res["output_dir"]) == []
    m = res["metrics"]
    assert m["r2"] > 0.3 and m["shap_model_evaluations"] > 0 and m["pc_ci_tests"] > 0
    report = pd.read_csv(tmp_path / "rca_result.csv", encoding="utf-8-sig")
    assert len(report) == 5 and report["confidence"].between(0, 1).all()
    ate = pd.read_csv(tmp_path / "ate_results.csv", encoding="utf-8-sig", index_col=0)
    # DoWhy is optional: without it the pipeline must fall back to OLS for every treatment.
    expected = "dowhy.backdoor.linear_regression" if importlib.util.find_spec("dowhy") else "ols_fallback"
    assert (ate["method"] == expected).all()
    cf = pd.read_csv(tmp_path / "counterfactuals.csv", encoding="utf-8-sig")
    if len(cf):
        assert (cf["predicted"] >= res["layer3"]["target_value"] - 1e-3).all()
        for con in dom.constraints:
            if con.type == "sum":
                np.testing.assert_allclose(cf[con.features].sum(1), con.total, atol=con.tol)
            if con.type == "ratio":
                r = cf[con.numerator] / cf[con.denominator]
                assert ((r >= con.min - 1e-6) & (r <= con.max + 1e-6)).all()


def test_rubber_root_causes_found(tmp_path):
    res = run_pipeline(load_domain(RUBBER), fast_cfg(tmp_path))
    ate = res["layer3"]["ate_table"]
    assert "S" in ate.index and ate.loc["S", "ATE"] > 0     # sulfur drives crosslink density


def test_reproducible(tmp_path):
    a = run_pipeline(load_domain(ALLOY), fast_cfg(tmp_path / "a"))
    b = run_pipeline(load_domain(ALLOY), fast_cfg(tmp_path / "b"))
    pd.testing.assert_frame_equal(a["report"], b["report"])


def test_ft_transformer_pipeline(tmp_path):
    res = run_pipeline(load_domain(ALLOY), fast_cfg(tmp_path, model={"arch": "ft_transformer"}))
    assert missing_outputs(res["output_dir"]) == []


def test_custom_domain_from_user_csv(tmp_path):
    """A brand-new material system defined only by YAML + CSV (no generator, minimize target)."""
    rng = np.random.RandomState(9)
    n = 240
    df = pd.DataFrame({"filler": rng.uniform(5, 30, n), "plasticizer": rng.uniform(0, 10, n),
                       "cure_temp": rng.uniform(120, 180, n), "resin": rng.choice(["A", "B"], n)})
    df["haze"] = 2 + 0.3 * df.filler + 0.5 * df.plasticizer - 0.01 * df.cure_temp \
        + (df.resin == "B") * 1.5 + rng.randn(n) * 0.5
    data_path = tmp_path / "film.csv"
    df.to_csv(data_path, index=False, encoding="utf-8-sig")
    dom_path = tmp_path / "film.yaml"
    dom_path.write_text("""
name: optical_film
target: {name: haze, unit: "%", direction: minimize}
tiers: [formulation, process]
features:
  - {name: filler, unit: wt%, tier: formulation, bounds: [5, 30], tunable: true}
  - {name: plasticizer, unit: wt%, tier: formulation, bounds: [0, 10], tunable: true}
  - {name: cure_temp, unit: degC, tier: process, bounds: [120, 180], tunable: true}
  - {name: resin, type: categorical, tier: formulation}
""", encoding="utf-8")
    hist = tmp_path / "hist.csv"
    pd.DataFrame({"feature": ["filler"], "validated": [1]}).to_csv(hist, index=False)
    out = tmp_path / "out"
    code = run_rca.main(["--domain", str(dom_path), "--data", str(data_path), "--output", str(out),
                         "--device", "cpu", "--fast", "--history", str(hist)])
    assert code == 0
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["domain"] == "optical_film"
    cf = pd.read_csv(out / "counterfactuals.csv", encoding="utf-8-sig")
    if len(cf):
        assert (cf["predicted"] <= summary["metrics"]["baseline"] + 0.5 + 1e-3).all()

    pred = tmp_path / "pred.csv"
    assert infer.main(["--model", str(out / "model.pt"), "--data", str(data_path),
                       "--output", str(pred), "--device", "cpu"]) == 0
    p = pd.read_csv(pred, encoding="utf-8-sig")
    assert np.abs(p["predicted"] - p["haze"]).mean() < 1.5
    bad = df.head(5).copy()
    bad.loc[0, "resin"] = "Z"
    bad_path = tmp_path / "bad.csv"
    bad.to_csv(bad_path, index=False)
    assert infer.main(["--model", str(out / "model.pt"), "--data", str(bad_path),
                       "--output", str(tmp_path / "x.csv"), "--device", "cpu"]) == 1
