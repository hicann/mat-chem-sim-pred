# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""NumPy reference for deterministic farthest-point sampling."""

from __future__ import annotations

import numpy as np


def farthest_point_sampling(points, sample_count):
    batch, point_count, _ = points.shape
    output = np.empty((batch, sample_count), dtype=np.int32)
    for batch_index in range(batch):
        minimum_distance = np.full((point_count,), np.inf, dtype=np.float32)
        selected = 0
        for sample in range(sample_count):
            output[batch_index, sample] = selected
            distance = ((points[batch_index] - points[batch_index, selected]) ** 2).sum(
                axis=-1
            )
            minimum_distance = np.minimum(minimum_distance, distance)
            selected = int(minimum_distance.argmax())
    return output
