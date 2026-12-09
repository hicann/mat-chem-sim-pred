# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Data-quality checks of a dataset against its domain pack.

Run before modelling so that problems surface as readable findings instead of
silent distortions downstream (e.g. a constant column breaks the PC
correlation matrix, an out-of-bounds recipe makes counterfactuals start from
an infeasible point, too few rows make the Fisher-Z tests unreliable).

Every finding has a severity:

* ``error``   – the analysis cannot run meaningfully; :func:`raise_on_errors` stops.
* ``warning`` – the analysis runs, but the affected result should be read with care.
* ``info``    – noteworthy facts (e.g. category frequencies).
"""
import logging
from dataclasses import asdict, dataclass
from typing import List

import numpy as np
import pandas as pd

from .domain import DomainSpec

logger = logging.getLogger(__name__)


@dataclass
class Finding:
    """One data-quality observation."""
    severity: str
    check: str
    column: str
    message: str
    count: int = 0


class DataQualityError(ValueError):
    """Raised when the data has error-level findings."""

    def __init__(self, findings: List[Finding]):
        self.findings = findings
        lines = [f"[{f.check}] {f.column}: {f.message}" for f in findings if f.severity == "error"]
        super().__init__("Data quality check failed:\n  " + "\n  ".join(lines))


def _check_size(domain: DomainSpec, df: pd.DataFrame, min_rows_per_feature: float) -> List[Finding]:
    n, d = len(df), len(domain.feature_names)
    out = []
    if n < 50:
        out.append(Finding("error", "sample_size", "*", f"only {n} rows; at least 50 are needed", n))
    elif n < min_rows_per_feature * d:
        out.append(Finding("warning", "sample_size", "*",
                           f"{n} rows for {d} features (< {min_rows_per_feature:g} per feature); "
                           "PC tests and SHAP tails will be noisy", n))
    return out


def _check_constant(domain: DomainSpec, df: pd.DataFrame) -> List[Finding]:
    out = []
    for name in domain.continuous + [domain.target.name]:
        if df[name].nunique(dropna=True) <= 1:
            sev = "error" if name == domain.target.name else "warning"
            out.append(Finding(sev, "constant", name, "column has a single value; it carries no information"))
    for name in domain.categorical:
        counts = df[name].astype(str).value_counts()
        if len(counts) <= 1:
            out.append(Finding("warning", "constant", name, "categorical column has a single level"))
        rare = counts[counts < 5]
        if len(rare):
            out.append(Finding("warning", "rare_category", name,
                               f"levels with < 5 rows: {sorted(rare.index.tolist())}", int(rare.sum())))
    return out


def _check_bounds(domain: DomainSpec, df: pd.DataFrame) -> List[Finding]:
    out = []
    for feat in domain.features:
        if feat.type != "continuous" or not feat.bounds:
            continue
        low, high = feat.bounds
        bad = int(((df[feat.name] < low) | (df[feat.name] > high)).sum())
        if bad:
            out.append(Finding("warning", "out_of_bounds", feat.name,
                               f"{bad} rows outside declared bounds [{low}, {high}] "
                               f"(observed {df[feat.name].min():.4g}…{df[feat.name].max():.4g})", bad))
    return out


def _check_collinearity(domain: DomainSpec, df: pd.DataFrame, threshold: float) -> List[Finding]:
    cols = [c for c in domain.continuous if df[c].nunique() > 1]
    if len(cols) < 2:
        return []
    corr = np.corrcoef(df[cols].to_numpy(dtype=float), rowvar=False)
    out = []
    for i, col_i in enumerate(cols):
        for j, col_j in enumerate(cols[i + 1:], start=i + 1):
            if abs(corr[i, j]) >= threshold:
                out.append(Finding("warning", "collinear", f"{col_i}~{col_j}",
                                   f"|r| = {abs(corr[i, j]):.3f}; their SHAP shares and causal edges are "
                                   "hard to separate (consider keeping one, or a ratio feature)"))
    return out


def _check_constraints(domain: DomainSpec, df: pd.DataFrame) -> List[Finding]:
    out = []
    for con in domain.constraints:
        if con.type == "sum":
            gap = (df[con.features].sum(axis=1) - con.total).abs()
            bad = int((gap > max(con.tol, 1e-6)).sum())
            if bad:
                out.append(Finding("warning", "constraint_sum", "+".join(con.features),
                                   f"{bad} rows do not sum to {con.total} (max gap {gap.max():.4g})", bad))
        elif con.type == "ratio":
            den = df[con.denominator].replace(0, np.nan)
            ratio = df[con.numerator] / den
            bad_mask = ratio.isna()
            if con.min is not None:
                bad_mask |= ratio < con.min - 1e-9
            if con.max is not None:
                bad_mask |= ratio > con.max + 1e-9
            bad = int(bad_mask.sum())
            if bad:
                out.append(Finding("warning", "constraint_ratio", f"{con.numerator}/{con.denominator}",
                                   f"{bad} rows outside [{con.min}, {con.max}]", bad))
    return out


def _check_outliers(domain: DomainSpec, df: pd.DataFrame, z_max: float) -> List[Finding]:
    out = []
    for name in domain.continuous + [domain.target.name]:
        col = df[name].astype(float)
        med = col.median()
        mad = (col - med).abs().median() * 1.4826
        if mad <= 0:
            continue
        n_out = int(((col - med).abs() / mad > z_max).sum())
        if n_out:
            out.append(Finding("info", "outlier", name, f"{n_out} rows beyond {z_max:g} robust σ", n_out))
    return out


def check_data(domain: DomainSpec, df: pd.DataFrame, collinear_threshold: float = 0.95,
               min_rows_per_feature: float = 10.0, outlier_z: float = 5.0) -> List[Finding]:
    """Run all checks on an already column-validated DataFrame (raw categorical labels)."""
    findings: List[Finding] = []
    findings += _check_size(domain, df, min_rows_per_feature)
    findings += _check_constant(domain, df)
    findings += _check_bounds(domain, df)
    findings += _check_collinearity(domain, df, collinear_threshold)
    findings += _check_constraints(domain, df)
    findings += _check_outliers(domain, df, outlier_z)
    return findings


def findings_frame(findings: List[Finding]) -> pd.DataFrame:
    """Findings as a DataFrame (errors first)."""
    order = {"error": 0, "warning": 1, "info": 2}
    rows = sorted((asdict(f) for f in findings), key=lambda r: order.get(r["severity"], 3))
    return pd.DataFrame(rows, columns=["severity", "check", "column", "message", "count"])


def raise_on_errors(findings: List[Finding]) -> None:
    """Raise DataQualityError if any finding is an error."""
    if any(f.severity == "error" for f in findings):
        raise DataQualityError(findings)


def print_findings(findings: List[Finding], limit: int = 12) -> None:
    """Short console summary."""
    if not findings:
        logger.info("  data quality: no issues found")
        return
    counts = {s: sum(f.severity == s for f in findings) for s in ("error", "warning", "info")}
    logger.info(f"  data quality: {counts['error']} error, {counts['warning']} warning, {counts['info']} info")
    for f in [f for f in findings if f.severity != "info"][:limit]:
        logger.info(f"    [{f.severity}] {f.check} {f.column}: {f.message}")
