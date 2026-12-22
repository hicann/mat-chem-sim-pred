# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Precision gate helpers for KairosPatchMetadataExpandFused."""

from __future__ import annotations

import math
from collections.abc import Iterable


def precision_passed(differences: Iterable[float], tolerance: float = 1e-5) -> bool:
    diffs = [float(d) for d in differences]
    return bool(diffs) and all(math.isfinite(d) and d <= tolerance for d in diffs)


def require_precision_pass(results: list[dict], tolerance: float = 1e-5) -> None:
    if not results:
        raise RuntimeError("Benchmark produced no results")
    failed = []
    for item in results:
        prec = item.get("precision", {})
        diff = float(prec.get("max_abs_diff", float("nan")))
        if prec.get("passed") is not True or not math.isfinite(diff) or diff > tolerance:
            failed.append(item.get("config", {}).get("name", "<unnamed>"))
    if failed:
        raise RuntimeError(f"Precision check failed for configs: {failed}")
