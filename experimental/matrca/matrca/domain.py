# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Material domain pack: everything domain-specific lives in one YAML file.

A domain pack declares the features (name, unit, continuous/categorical,
causal tier, process bounds, whether the process engineer may tune it), the
target property and its desired direction, expert causal priors, and recipe
constraints. The RCA engine itself contains no material-specific names.

Causal tiers encode temporal / physical order, e.g.
``composition → process → structure`` with the target property always last;
an edge from a later tier to an earlier one is forbidden.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml


@dataclass
class FeatureSpec:
    """One input variable of the material system."""
    name: str
    type: str = "continuous"
    unit: str = ""
    tier: Optional[str] = None
    bounds: Optional[List[float]] = None
    tunable: bool = False
    categories: Optional[List[str]] = None
    description: str = ""


@dataclass
class TargetSpec:
    """The performance property being diagnosed."""
    name: str
    unit: str = ""
    direction: str = "maximize"


@dataclass
class ConstraintSpec:
    """Recipe constraint.

    ``sum``: features add up to ``total`` (± ``tol``); if ``balance`` is set,
    that feature absorbs the difference (e.g. Al as balance element).
    ``ratio``: ``min <= numerator / denominator <= max``.
    """
    type: str
    features: List[str] = field(default_factory=list)
    total: float = 100.0
    balance: Optional[str] = None
    tol: float = 1e-3
    numerator: Optional[str] = None
    denominator: Optional[str] = None
    min: Optional[float] = None
    max: Optional[float] = None
    description: str = ""


def _validate_feature(feat, tiers):
    """Raise ValueError when one feature declaration is inconsistent."""
    if feat.type not in ("continuous", "categorical"):
        raise ValueError(f"{feat.name}: type must be continuous or categorical")
    if feat.tier is not None and tiers and feat.tier not in tiers:
        raise ValueError(f"{feat.name}: tier {feat.tier!r} not in tiers {tiers}")
    if feat.tunable and (feat.type != "continuous" or not feat.bounds):
        raise ValueError(f"{feat.name}: tunable features must be continuous with bounds")
    if feat.bounds is not None and (len(feat.bounds) != 2 or float(feat.bounds[0]) >= float(feat.bounds[1])):
        raise ValueError(f"{feat.name}: bounds must be [low, high] with low < high, got {feat.bounds}")
    if feat.categories is not None and feat.type != "categorical":
        raise ValueError(f"{feat.name}: only categorical features may list categories")


def _validate_edges(edges, known):
    """Raise ValueError when a prior edge names an unknown variable."""
    for edge in edges:
        for node in edge[:2]:
            if node not in known:
                raise ValueError(f"Edge {edge[:2]} refers to unknown variable {node!r}")


def _validate_ratio_constraint(con):
    if not (con.numerator and con.denominator):
        raise ValueError("ratio constraint needs numerator and denominator")
    if con.min is None and con.max is None:
        raise ValueError(f"ratio constraint {con.numerator}/{con.denominator} needs min and/or max")


def _validate_sum_constraint(con):
    if len(con.features) < 2:
        raise ValueError("sum constraint needs at least two features")
    if con.balance and con.balance not in con.features:
        raise ValueError(f"sum constraint balance {con.balance!r} must be one of its features")


def _validate_constraint(con, names):
    """Raise ValueError when a recipe constraint is malformed or names an unknown feature."""
    used = list(con.features) + [con.balance, con.numerator, con.denominator]
    for node in [u for u in used if u]:
        if node not in names:
            raise ValueError(f"Constraint refers to unknown feature {node!r}")
    if con.type == "ratio":
        _validate_ratio_constraint(con)
    elif con.type == "sum":
        _validate_sum_constraint(con)
    else:
        raise ValueError(f"Unknown constraint type {con.type!r}")


@dataclass
class DomainSpec:
    """A complete material domain pack."""
    name: str
    target: TargetSpec
    features: List[FeatureSpec]
    description: str = ""
    tiers: List[str] = field(default_factory=list)
    required_edges: List[List[str]] = field(default_factory=list)
    forbidden_edges: List[List[str]] = field(default_factory=list)
    constraints: List[ConstraintSpec] = field(default_factory=list)
    synthetic: Dict = field(default_factory=dict)

    def __post_init__(self):
        names = [f.name for f in self.features]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate feature names in domain {self.name}")
        if self.target.name in names:
            raise ValueError("Target must not also be listed as a feature")
        if self.target.direction not in ("maximize", "minimize"):
            raise ValueError("target.direction must be maximize or minimize")
        for feat in self.features:
            _validate_feature(feat, self.tiers)
        _validate_edges(self.required_edges + self.forbidden_edges, set(names) | {self.target.name})
        for con in self.constraints:
            _validate_constraint(con, names)

    # ── convenience views ────────────────────────────────────────────
    @property
    def feature_names(self):
        """All feature names in declaration order."""
        return [f.name for f in self.features]

    @property
    def continuous(self):
        """Names of continuous features."""
        return [f.name for f in self.features if f.type == "continuous"]

    @property
    def categorical(self):
        """Names of categorical features."""
        return [f.name for f in self.features if f.type == "categorical"]

    def feature(self, name):
        """Return the FeatureSpec called ``name``."""
        for feat in self.features:
            if feat.name == name:
                return feat
        raise KeyError(name)

    def tunable_bounds(self):
        """{feature: (low, high)} for features the engineer may adjust."""
        return {f.name: (float(f.bounds[0]), float(f.bounds[1])) for f in self.features if f.tunable}

    def tier_index(self, name):
        """Position of a variable in the causal order; the target is always last; None if unknown."""
        if name == self.target.name:
            return len(self.tiers)
        tier = self.feature(name).tier if name in self.feature_names else None
        return self.tiers.index(tier) if tier in self.tiers else None

    def is_forbidden(self, src, dst):
        """True if expert knowledge rules out a direct causal edge src → dst."""
        if src == self.target.name:
            return True
        if [src, dst] in [e[:2] for e in self.forbidden_edges]:
            return True
        t_src, t_dst = self.tier_index(src), self.tier_index(dst)
        return t_src is not None and t_dst is not None and t_src > t_dst


def _build(cls, data, where):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    allowed = set(cls.__dataclass_fields__)
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed keys are {sorted(allowed)}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def load_domain(path):
    """Load and validate a domain pack YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            raw = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path} is not valid YAML: {exc}") from exc
    return domain_from_dict(raw)


def domain_from_dict(raw):
    """Build a DomainSpec from a plain dict (as parsed from YAML)."""
    if not isinstance(raw, dict):
        raise ValueError("Domain pack must be a YAML mapping")
    missing = [k for k in ("name", "target", "features") if k not in raw]
    if missing:
        raise ValueError(f"Domain pack is missing required keys: {missing}")
    allowed = set(DomainSpec.__dataclass_fields__)
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Domain pack has unknown keys {unknown}; allowed keys are {sorted(allowed)}")
    raw = dict(raw)
    raw["target"] = _build(TargetSpec, raw["target"], "target")
    if not raw["features"]:
        raise ValueError("Domain pack needs at least one feature")
    raw["features"] = [_build(FeatureSpec, f, f"features[{i}]") for i, f in enumerate(raw["features"])]
    raw["constraints"] = [_build(ConstraintSpec, c, f"constraints[{i}]")
                          for i, c in enumerate(raw.get("constraints") or [])]
    raw["required_edges"] = [list(e) for e in raw.get("required_edges") or []]
    raw["forbidden_edges"] = [list(e) for e in raw.get("forbidden_edges") or []]
    raw["tiers"] = list(raw.get("tiers") or [])
    raw["synthetic"] = dict(raw.get("synthetic") or {})
    return DomainSpec(**raw)
