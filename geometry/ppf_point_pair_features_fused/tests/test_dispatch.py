# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "support"))

from matchem_binding_test_support import DispatchTensor, load_operator_module

DISPATCH = load_operator_module(
    Path(__file__).parents[1], "ppf_dispatch", "dispatch.py"
)


def test_contract_accepts_contiguous_npu_inputs():
    position = DispatchTensor((8, 3), "torch.float32")
    normal = DispatchTensor((8, 3), "torch.float32")
    source = DispatchTensor((16,), "torch.int32")
    target = DispatchTensor((16,), "torch.int32")
    assert DISPATCH.supports(position, normal, source, target)


def test_contract_falls_back_for_unsupported_layout_or_empty_edges():
    position = DispatchTensor((8, 3), "torch.float32", contiguous=False)
    normal = DispatchTensor((8, 3), "torch.float32")
    source = DispatchTensor((16,), "torch.int32")
    target = DispatchTensor((16,), "torch.int32")
    assert not DISPATCH.supports(position, normal, source, target)
    position = DispatchTensor((8, 3), "torch.float32")
    assert not DISPATCH.supports(
        position,
        normal,
        DispatchTensor((0,), "torch.int32"),
        DispatchTensor((0,), "torch.int32"),
    )
