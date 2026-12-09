# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Run configuration (analysis budgets and options). Material knowledge lives in the domain pack."""
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import List, Optional

import yaml


@dataclass
class DataConfig:
    """Input data; empty ``path`` means the domain's synthetic demo data."""
    path: Optional[str] = None
    n_synthetic: Optional[int] = None
    test_size: float = 0.15
    stop_on_quality_errors: bool = True
    collinear_threshold: float = 0.95
    min_rows_per_feature: float = 10.0


@dataclass
class ModelConfig:
    """Surrogate model. ``arch``: mlp | ft_transformer. ``lr`` null → 1e-3 (mlp) / 3e-3 (ft_transformer)."""
    arch: str = "mlp"
    hidden: List[int] = field(default_factory=lambda: [64, 32])
    d_token: int = 32
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.0
    lr: Optional[float] = None
    weight_decay: float = 1e-3
    max_epochs: int = 3000
    patience: int = 200
    val_fraction: float = 0.15
    batch_size: int = 0
    device: str = "auto"


@dataclass
class AnomalyConfig:
    """Anomalous samples: predicted worse than mean ∓ sigma·std (direction-aware), else worst percentile."""
    sigma: float = 1.5
    fallback_percentile: float = 15.0


@dataclass
class ExplainConfig:
    """Layer 1 (device-batched SHAP)."""
    n_background: int = 80
    n_permutations: int = 128
    stability_runs: int = 30
    stability_permutations: int = 32
    perturb_std: float = 0.01
    cv_stable: float = 0.10
    cv_unstable: float = 0.30
    h_top_k: int = 6
    h_grid: int = 8
    h_threshold: float = 0.10


@dataclass
class CausalConfig:
    """Layer 2 (device-batched stable PC)."""
    alpha: float = 0.05
    top_n: int = 8
    min_samples: int = 100
    max_depth: Optional[int] = None


@dataclass
class InterventionConfig:
    """Layer 3: effects + gradient counterfactuals."""
    n_refutation: int = 20
    refute_ratio: float = 0.3
    backdoor_pool: int = 6
    max_backdoor: int = 4
    cate_covariates: int = 6
    target_value: Optional[float] = None
    target_tolerance: float = 0.5
    max_vary: int = 5
    n_counterfactuals: int = 3
    cf_restarts: int = 64
    cf_steps: int = 300
    cf_lr: float = 0.05
    cf_l1_weight: float = 0.05


@dataclass
class ReportConfig:
    """Final report and confidence weights."""
    top_k: int = 5
    history_file: Optional[str] = None
    history_prior: float = 0.5
    w_stability: float = 0.30
    w_deviation: float = 0.25
    w_causal: float = 0.25
    w_history: float = 0.20
    formats: List[str] = field(default_factory=lambda: ["md", "html", "json"])


@dataclass
class RunConfig:
    """Top-level run configuration."""
    seed: int = 42
    output_dir: str = "output"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    def to_dict(self):
        """Plain dict for logging."""
        return asdict(self)


def _update(obj, values, prefix=""):
    names = {f.name for f in fields(obj)}
    for key, val in (values or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key: {prefix}{key}")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            if not isinstance(val, dict):
                raise TypeError(f"Config section {prefix}{key} must be a mapping")
            _update(cur, val, prefix=f"{prefix}{key}.")
        else:
            setattr(obj, key, val)
    return obj


def load_config(path=None, overrides=None):
    """Defaults ← YAML file ← overrides dict."""
    cfg = RunConfig()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            _update(cfg, yaml.safe_load(fh) or {})
    if overrides:
        _update(cfg, overrides)
    return cfg


def fast_overrides():
    """Small budgets for smoke tests / CI (well under a minute on a laptop CPU)."""
    return {
        "model": {"max_epochs": 600, "patience": 80},
        "explain": {"n_background": 20, "n_permutations": 16, "stability_runs": 6,
                    "stability_permutations": 8, "h_top_k": 3, "h_grid": 4},
        "intervention": {"n_refutation": 5, "n_counterfactuals": 2, "cf_restarts": 16, "cf_steps": 100},
    }
