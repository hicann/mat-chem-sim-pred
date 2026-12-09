# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Human-readable report exports: Markdown, self-contained HTML and machine-readable JSON.

The CSV files remain the primary, complete outputs; these exports put the
key results of one analysis on a single page for engineers and reviewers.
"""
import html
import json
import logging
import os
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


SUPPORTED_FORMATS = ("md", "html", "json")


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return str(value)


def _md_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or len(df) == 0:
        return "_(none)_\n"
    df = df.head(max_rows)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _html_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or len(df) == 0:
        return "<p class='none'>(none)</p>"
    df = df.head(max_rows)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def collect_sections(domain, result: Dict) -> Dict[str, pd.DataFrame]:
    """Gather the tables that go into the exported report."""
    l2, l3 = result["layer2"], result["layer3"]
    report = result["report"].reset_index()
    edges = pd.DataFrame([{"source": s, "target": t} for s, t in l2["dag"].edges()])
    ate = l3["ate_table"].reset_index()
    cf = l3["counterfactuals"]
    vary = l3["vary"]
    cf_cols = [c for c in vary + ["predicted", "n_changed", "delta_L1"] if c in getattr(cf, "columns", [])]
    cf_view = cf[cf_cols] if len(cf) else pd.DataFrame()
    if len(cf_view):
        idx = [domain.feature_names.index(f) for f in vary]
        current = pd.DataFrame([dict(zip(vary, np.asarray(result["x_query"])[idx]))])
        current["predicted"] = result["metrics"]["query_pred"]
        current.insert(0, "recipe", "current")
        cf_view = pd.concat([current, cf_view.assign(recipe=[f"option {i + 1}" for i in range(len(cf_view))])],
                            ignore_index=True)[["recipe"] + cf_cols]
    quality = result.get("quality")
    return {
        "Root causes": report,
        "Causal graph edges": edges,
        "Average treatment effects": ate,
        "Counterfactual recipes": cf_view,
        "Data quality": quality if quality is not None else pd.DataFrame(),
    }


def _summary_lines(domain, metrics: Dict) -> List[str]:
    sign = "higher is better" if domain.target.direction == "maximize" else "lower is better"
    return [
        f"Domain: {domain.name} — {domain.description}".rstrip(" —"),
        f"Target: {domain.target.name} [{domain.target.unit}] ({sign})",
        f"Data: {metrics['source']} — {metrics['n_train']} train / {metrics['n_test']} test rows",
        f"Surrogate: {metrics['arch']} on {metrics['device']}, R² = {metrics['r2']:.3f}, MAE = {metrics['mae']:.3g}",
        f"Query sample: row {metrics['query_row']}, predicted {metrics['query_pred']:.4g} "
        f"vs baseline {metrics['baseline']:.4g}",
        f"Compute: {metrics['shap_model_evaluations']:,} surrogate evaluations (SHAP), "
        f"{metrics['pc_ci_tests']:,} CI tests (PC), stage seconds {metrics['stage_seconds']}",
    ]


def to_markdown(domain, result: Dict) -> str:
    """Render the report as Markdown."""
    parts = [f"# Root-cause analysis: {domain.target.name}\n"]
    parts += [f"- {line}" for line in _summary_lines(domain, result["metrics"])]
    parts.append("")
    for title, table in collect_sections(domain, result).items():
        parts.append(f"## {title}\n")
        parts.append(_md_table(table))
    return "\n".join(parts)


_CSS = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}"
        "table{border-collapse:collapse;margin:.5em 0 1.5em;font-size:13px}"
        "th,td{border:1px solid #ccc;padding:4px 8px;text-align:left}th{background:#f2f2f2}"
        "h1{font-size:22px}h2{font-size:17px;margin-top:1.6em}.none{color:#888}")


def to_html(domain, result: Dict) -> str:
    """Render the report as a self-contained HTML page (no external assets)."""
    items = "".join(f"<li>{html.escape(line)}</li>" for line in _summary_lines(domain, result["metrics"]))
    sections = "".join(f"<h2>{html.escape(title)}</h2>{_html_table(table)}"
                       for title, table in collect_sections(domain, result).items())
    title = html.escape(f"Root-cause analysis: {domain.target.name}")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<style>{_CSS}</style></head><body><h1>{title}</h1><ul>{items}</ul>{sections}</body></html>")


def _json_safe(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def to_json(domain, result: Dict) -> str:
    """Machine-readable report (for MES/LIMS integration)."""
    sections = collect_sections(domain, result)
    payload = {
        "domain": domain.name,
        "target": {"name": domain.target.name, "unit": domain.target.unit, "direction": domain.target.direction},
        "metrics": result["metrics"],
        "sections": {k: [{c: _json_safe(v) for c, v in row.items()} for row in t.to_dict("records")]
                     for k, t in sections.items()},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=_json_safe)


def export_reports(domain, result: Dict, out_dir: str, formats: Iterable[str]) -> List[str]:
    """Write report.<fmt> for each requested format; returns the written paths."""
    renderers = {"md": to_markdown, "html": to_html, "json": to_json}
    paths = []
    for fmt in formats:
        fmt = fmt.strip().lower()
        if not fmt:
            continue
        if fmt not in renderers:
            raise ValueError(f"Unknown report format {fmt!r}; supported: {SUPPORTED_FORMATS}")
        path = os.path.join(out_dir, f"report.{fmt}")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(renderers[fmt](domain, result))
        paths.append(path)
        logger.info(f"  [saved] report.{fmt}")
    return paths
