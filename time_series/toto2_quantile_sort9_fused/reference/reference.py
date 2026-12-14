# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for Toto2QuantileSort9Fused (NumPy).

Layout: values shaped [9, groups], sort along axis 0 (quantile axis).
"""

from __future__ import annotations

import numpy as np

K = 9


def toto2_quantile_sort9_fused(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[0] != K:
        raise ValueError(f"values must be [{K}, groups], got {values.shape}")
    if values.shape[1] <= 0:
        raise ValueError("groups must be positive")
    return np.sort(values.astype(np.float32, copy=False), axis=0)
