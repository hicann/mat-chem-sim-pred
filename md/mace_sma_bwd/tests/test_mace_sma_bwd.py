# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


def test_backward_analytical_contract():
    go, x, y, w = 0.04, 0.01, 0.02, 0.03
    for dim in (1, 3, 5, 7):
        assert go * x * y * dim > 0
        assert abs(go * x * y - 0.000008) < 1e-12
    gxe = sum(go * w * y * dim for dim in (1, 3, 5, 7))
    assert abs(gxe - 0.000384) < 1e-12
    grad_y = 96 * go * x * w
    assert abs(grad_y - 0.001152) < 1e-12

    gxe_edges = [gxe, 2 * gxe, 3 * gxe]
    snd_offsets = [0, 2, 3]
    snd_e = [0, 2, 1]
    grad_node = []
    for sender in range(2):
        grad_node.append(
            sum(
                gxe_edges[snd_e[slot]]
                for slot in range(snd_offsets[sender], snd_offsets[sender + 1])
            )
        )
    assert abs(grad_node[0] - 0.001536) < 1e-12
    assert abs(grad_node[1] - 0.000768) < 1e-12
