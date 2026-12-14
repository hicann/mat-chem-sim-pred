# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Small shared helpers for the seven prototype benchmark scripts."""

import math


def precision_passed(differences, tolerance):
    """Reject nonfinite errors and require each output to satisfy the tolerance."""
    differences = tuple(differences)
    return bool(differences) and all(
        math.isfinite(x) and x < tolerance for x in differences
    )


def require_precision_pass(results):
    """Make numerical failure observable to callers and CI via a nonzero exit."""
    if not results or any(
        result.get("precision", {}).get("passed") is not True for result in results
    ):
        raise RuntimeError(
            "Numerical validation failed; inspect the recorded benchmark results."
        )
