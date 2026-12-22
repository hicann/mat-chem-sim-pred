# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Precision gate helpers for QuantileHuberMonotonicRearrangeGradFused."""

from __future__ import annotations

from collections.abc import Iterable


def precision_passed(differences: Iterable[float], tolerance: float = 1e-4) -> bool:
    return all(float(d) <= tolerance for d in differences)


def require_precision_pass(results: list[dict], tolerance: float = 1e-4) -> None:
    failed = []
    for item in results:
        prec = item.get("precision", {})
        if not prec.get("passed", False) or float(prec["max_abs_diff"]) > tolerance:
            failed.append(item["config"]["name"])
    if failed:
        raise RuntimeError(f"Precision check failed for configs: {failed}")
