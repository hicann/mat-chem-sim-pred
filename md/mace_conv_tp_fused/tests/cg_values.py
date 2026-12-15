# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real Clebsch-Gordan coefficients of the small triples used by the tests and the NPU smoke.

``CG[(l1, l2, l3)]`` is indexed ``[m3, m1, m2]`` with ``m = -l..l`` and follows the e3nn convention.
These are the textbook values: identity for ``0 x l -> l``, the dot product for ``1 x 1 -> 0``, the
cross product for ``1 x 1 -> 1`` and the traceless symmetric product for ``1 x 1 -> 2``.
"""

import numpy as np

S2 = 2.0**0.5
S3 = 3.0**0.5
S6 = 6.0**0.5

CG = {
    (0, 0, 0): np.ones((1, 1, 1)),
    (0, 1, 1): np.eye(3).reshape(3, 1, 3),
    (1, 0, 1): np.eye(3).reshape(3, 3, 1),
    (1, 1, 0): np.eye(3).reshape(1, 3, 3) / S3,
    (1, 1, 1): np.array(
        [
            [[0, 0, 0], [0, 0, 1 / S2], [0, -1 / S2, 0]],
            [[0, 0, -1 / S2], [0, 0, 0], [1 / S2, 0, 0]],
            [[0, 1 / S2, 0], [-1 / S2, 0, 0], [0, 0, 0]],
        ]
    ),
    (1, 1, 2): np.array(
        [
            [[0, 0, 1 / S2], [0, 0, 0], [1 / S2, 0, 0]],
            [[0, 1 / S2, 0], [1 / S2, 0, 0], [0, 0, 0]],
            [[-1 / S6, 0, 0], [0, 2 / S6, 0], [0, 0, -1 / S6]],
            [[0, 0, 0], [0, 0, 1 / S2], [0, 1 / S2, 0]],
            [[-1 / S2, 0, 0], [0, 0, 0], [0, 0, 1 / S2]],
        ]
    ),
}
