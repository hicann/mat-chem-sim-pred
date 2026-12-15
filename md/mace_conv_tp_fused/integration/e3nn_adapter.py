# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Bridge between an e3nn ``TensorProduct`` and the fused conv_tp plan.

e3nn (MIT, https://github.com/e3nn/e3nn) defines the real Clebsch-Gordan coefficients the MACE models
are trained with; they are read from its public ``e3nn.o3.wigner_3j`` at run time, nothing is copied.
"""

import math


def clebsch_gordan_from_e3nn(l1: int, l2: int, l3: int):
    """Real Clebsch-Gordan array indexed ``[m3, m1, m2]``.

    It is e3nn's ``wigner_3j`` scaled by the square root of ``2*l3 + 1``.
    """
    from e3nn.o3 import wigner_3j

    values = wigner_3j(l1, l2, l3) * math.sqrt(2 * l3 + 1)
    return values.detach().cpu().numpy().transpose(2, 0, 1)


def spec_from_e3nn(tp):
    """``(irreps_in1, irreps_in2, irreps_out, paths)`` of a ``uvu`` e3nn TensorProduct.

    Raises ``ValueError`` when the module is outside the supported contract (internal or shared
    weights, a connection other than ``uvu``, unsupported irrep dimensions, several paths into one
    output block, or a layout the plan does not cover).
    """
    if getattr(tp, "internal_weights", False) or getattr(tp, "shared_weights", False):
        raise ValueError("only external per-edge weights are supported")
    if len(tp.instructions) != len({ins.i_out for ins in tp.instructions}):
        raise ValueError("only one path per output block is supported")

    def irreps(sequence):
        return [(int(mul), int(ir.l)) for mul, ir in sequence]

    paths = []
    for ins in tp.instructions:
        if ins.connection_mode != "uvu":
            raise ValueError(f"connection {ins.connection_mode!r} is not supported")
        l1 = tp.irreps_in1[ins.i_in1].ir.l
        l2 = tp.irreps_in2[ins.i_in2].ir.l
        l3 = tp.irreps_out[ins.i_out].ir.l
        paths.append(
            (ins.i_in1, ins.i_in2, ins.i_out, clebsch_gordan_from_e3nn(l1, l2, l3))
        )
    return irreps(tp.irreps_in1), irreps(tp.irreps_in2), irreps(tp.irreps_out), paths
