# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Data-quality checks, domain-pack error messages, report exports and CLI exit codes."""
import json
import os

import numpy as np
import pandas as pd
import pytest

import run_rca
from matrca.config import fast_overrides, load_config
from matrca.datasets import generate
from matrca.domain import domain_from_dict, load_domain
from matrca.export import SUPPORTED_FORMATS, export_reports
from matrca.pipeline import run_pipeline
from matrca.validation import DataQualityError, check_data, findings_frame, raise_on_errors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def domain_path(name):
    return os.path.join(ROOT, "domains", f"{name}.yaml")


def small_domain(**extra):
    raw = {"name": "toy", "target": {"name": "y"},
           "features": [{"name": "a", "bounds": [0, 1]}, {"name": "b"}, {"name": "c"},
                        {"name": "k", "type": "categorical"}]}
    raw.update(extra)
    return domain_from_dict(raw)


def toy_frame(n=200, seed=0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({"a": rng.uniform(0, 1, n), "b": rng.randn(n), "c": rng.randn(n),
                       "k": rng.choice(["p", "q"], n)})
    df["y"] = df.a + df.b + rng.randn(n) * 0.1
    return df


def checks(findings):
    return {(f.severity, f.check, f.column) for f in findings}


# ── data quality ─────────────────────────────────────────────────────────
def test_clean_data_has_no_errors():
    findings = check_data(small_domain(), toy_frame())
    assert not [f for f in findings if f.severity == "error"]
    raise_on_errors(findings)


def test_detects_bounds_constant_collinear_rare():
    df = toy_frame()
    df.loc[:9, "a"] = 5.0                       # out of bounds
    df["c"] = 1.0                               # constant
    df["b"] = df["a"] * 2 + 1e-6 * np.arange(len(df))   # collinear with a
    df.loc[:2, "k"] = "rare"
    found = checks(check_data(small_domain(), df))
    assert ("warning", "out_of_bounds", "a") in found
    assert ("warning", "constant", "c") in found
    assert ("warning", "collinear", "a~b") in found
    assert ("warning", "rare_category", "k") in found


def test_constant_target_is_error():
    df = toy_frame()
    df["y"] = 3.0
    findings = check_data(small_domain(), df)
    with pytest.raises(DataQualityError, match="constant"):
        raise_on_errors(findings)


def test_sample_size_rules():
    dom = small_domain()
    assert ("error", "sample_size", "*") in checks(check_data(dom, toy_frame(40)))
    assert ("warning", "sample_size", "*") in checks(check_data(dom, toy_frame(60), min_rows_per_feature=20))


def test_constraint_violations_in_data():
    dom = small_domain(constraints=[{"type": "ratio", "numerator": "a", "denominator": "c", "max": 0.0}])
    df = toy_frame()
    df["c"] = 1.0 + np.abs(df["c"])
    assert ("warning", "constraint_ratio", "a/c") in checks(check_data(dom, df))
    alloy = load_domain(domain_path("aluminium_7xxx"))
    raw = generate("aluminium_7xxx", 120)
    assert not [f for f in check_data(alloy, raw) if f.check == "constraint_sum"]
    raw.loc[:4, "Al"] += 1.0
    hit = [f for f in check_data(alloy, raw) if f.check == "constraint_sum"]
    assert hit and hit[0].count == 5


def test_findings_frame_sorted_by_severity():
    df = toy_frame()
    df["y"] = 1.0
    df.loc[:9, "a"] = 9.0
    frame = findings_frame(check_data(small_domain(), df))
    assert list(frame.columns) == ["severity", "check", "column", "message", "count"]
    assert frame["severity"].iloc[0] == "error"


# ── domain-pack error messages ──────────────────────────────────────────
@pytest.mark.parametrize("patch, msg", [
    ({"features": []}, "at least one feature"),
    ({"features": [{"name": "a", "colour": "red"}]}, "unknown keys"),
    ({"features": [{"name": "a", "bounds": [3, 1]}]}, "low < high"),
    ({"features": [{"name": "a", "categories": ["x"]}]}, "only categorical"),
    ({"constraints": [{"type": "ratio", "numerator": "a", "denominator": "b"}]}, "min and/or max"),
    ({"constraints": [{"type": "sum", "features": ["a", "b"], "balance": "c"}]}, "balance"),
    ({"extra_section": 1}, "unknown keys"),
])
def test_domain_errors_are_explicit(patch, msg):
    raw = {"name": "x", "target": {"name": "t"},
           "features": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}
    raw.update(patch)
    with pytest.raises(ValueError, match=msg):
        domain_from_dict(raw)


def test_domain_missing_keys_and_bad_yaml(tmp_path):
    with pytest.raises(ValueError, match="missing required keys"):
        domain_from_dict({"name": "x"})
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid YAML"):
        load_domain(str(bad))


# ── exports ─────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def epoxy_result(tmp_path_factory):
    out = tmp_path_factory.mktemp("epoxy")
    ov = fast_overrides()
    ov.update({"output_dir": str(out), "causal": {"top_n": 9}})  # all continuous variables enter PC
    ov["model"]["device"] = "cpu"
    dom = load_domain(domain_path("epoxy_cfrp"))
    return dom, run_pipeline(dom, load_config(None, ov)), out


def test_epoxy_domain_mediator(epoxy_result):
    _, res, _ = epoxy_result
    dag = res["layer2"]["dag"]
    assert dag.has_edge("cure_pressure", "void_content")          # expert edge
    assert dag.has_edge("void_content", "ILSS")
    assert not any(dag.has_edge("void_content", f) for f in ("cure_temp", "cure_time", "fiber_vf"))


def test_all_report_formats_written(epoxy_result):
    _, _, out = epoxy_result
    for fmt in SUPPORTED_FORMATS:
        assert (out / f"report.{fmt}").exists()
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## Root causes" in md and "ILSS" in md and "| rank |" in md
    page = (out / "report.html").read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>") and "<table>" in page and "http" not in page
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["target"]["name"] == "ILSS"
    assert len(data["sections"]["Root causes"]) == 5
    recipes = data["sections"]["Counterfactual recipes"]
    if recipes:
        assert recipes[0]["recipe"] == "current"


def test_export_rejects_unknown_format(epoxy_result, tmp_path):
    dom, res, _ = epoxy_result
    with pytest.raises(ValueError, match="Unknown report format"):
        export_reports(dom, res, str(tmp_path), ["pdf"])


# ── CLI exit codes ──────────────────────────────────────────────────────
def test_cli_invalid_domain_and_quality_error(tmp_path):
    bad_dom = tmp_path / "d.yaml"
    bad_dom.write_text("name: x\ntarget: {name: y}\nfeatures: [{name: a, tunable: true}]\n", encoding="utf-8")
    assert run_rca.main(["--domain", str(bad_dom), "--fast"]) == 2

    dom = tmp_path / "toy.yaml"
    dom.write_text("name: toy\ntarget: {name: y}\nfeatures: [{name: a}, {name: b}]\n", encoding="utf-8")
    df = toy_frame()[["a", "b", "y"]]
    df["y"] = 1.0
    data = tmp_path / "toy.csv"
    df.to_csv(data, index=False)
    args = ["--domain", str(dom), "--data", str(data), "--fast", "--device", "cpu",
            "--output", str(tmp_path / "o")]
    assert run_rca.main(args) == 3
    assert (tmp_path / "o" / "data_quality.csv").exists()


def test_cli_report_format_selection(tmp_path):
    out = tmp_path / "o"
    code = run_rca.main(["--domain", domain_path("aluminium_7xxx"), "--fast", "--device", "cpu",
                         "--output", str(out), "--report-format", "md"])
    assert code == 0
    assert (out / "report.md").exists() and not (out / "report.html").exists()
