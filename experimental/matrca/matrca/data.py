# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Dataset loading, validation and categorical encoding driven by a domain pack."""
import logging

import numpy as np
import pandas as pd

from .datasets import generate

logger = logging.getLogger(__name__)


class EncodedDataset:
    """Numeric view of a dataset.

    Attributes:
        raw: the original DataFrame (categorical columns as text).
        frame: features + target, categorical columns replaced by integer codes.
        categories: {categorical feature: [label for code 0, 1, ...]}.
    """

    def __init__(self, domain, raw, categories=None):
        self.domain = domain
        self.raw = raw.reset_index(drop=True)
        self.categories = dict(categories or {})
        frame = self.raw[domain.feature_names + [domain.target.name]].copy()
        for name in domain.categorical:
            if name not in self.categories:
                spec = domain.feature(name).categories
                self.categories[name] = list(spec) if spec else sorted(frame[name].astype(str).unique())
            mapping = {v: i for i, v in enumerate(self.categories[name])}
            labels = frame[name].astype(str)
            unknown = sorted(set(labels) - set(mapping))
            if unknown:
                raise ValueError(f"{name}: unknown categories {unknown}; known {self.categories[name]}")
            frame[name] = labels.map(mapping).astype(np.int64)
        self.frame = frame

    @property
    def x(self):
        """Feature matrix as float64 (categorical columns hold integer codes)."""
        return self.frame[self.domain.feature_names].to_numpy(dtype=np.float64)

    @property
    def y(self):
        """Target vector."""
        return self.frame[self.domain.target.name].to_numpy(dtype=np.float64)

    def cardinalities(self):
        """{categorical feature: number of categories}."""
        return {k: len(v) for k, v in self.categories.items()}


def validate_frame(domain, df, source="data"):
    """Check columns and types; drop rows with missing values. Returns a cleaned copy."""
    required = domain.feature_names + [domain.target.name]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing columns: {missing}")
    df = df.copy()
    for col in domain.continuous + [domain.target.name]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    if len(df) < before:
        logger.info(f"  [data] dropped {before - len(df)} rows with missing values")
    if len(df) < 50:
        raise ValueError(f"Too few usable rows ({len(df)}); at least 50 are needed")
    return df


def load_dataset(domain, path=None, n_synthetic=None, seed=42):
    """Read a CSV (UTF-8 / UTF-8-BOM) or generate the domain's synthetic demo data."""
    if path:
        df = pd.read_csv(path, encoding="utf-8-sig")
        source = str(path)
    else:
        gen = domain.synthetic.get("generator")
        if not gen:
            raise ValueError(f"Domain {domain.name} has no synthetic generator; pass a data file")
        df = generate(gen, n=n_synthetic or int(domain.synthetic.get("n", 300)), seed=seed)
        source = f"synthetic:{gen}"
    return EncodedDataset(domain, validate_frame(domain, df, source)), source
