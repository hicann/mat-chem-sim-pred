# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
from functools import partial
from pathlib import Path

from integration import dispatch, supports

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "support"))

from matchem_binding_test_support import DispatchTensor, assert_dispatch


def test_node_attention_dispatch_and_edge_mode_fallback():
    i32 = "torch.int32"
    f32 = "torch.float32"
    args = (
        DispatchTensor((3,), i32),
        DispatchTensor((4,), i32),
        DispatchTensor((2,), f32),
        DispatchTensor((4,), i32),
        DispatchTensor((4,), i32),
        DispatchTensor((4,), i32),
        DispatchTensor((3,), f32),
        DispatchTensor((3, 2, 8), f32),
        DispatchTensor((4, 2), f32),
    )
    assert supports(*args, max_edge_size=2, max_node_degree=2, structure_validated=True)
    select = partial(
        dispatch, max_edge_size=2, max_node_degree=2, structure_validated=True
    )
    assert_dispatch(select, "custom", *args, training=True)
    assert_dispatch(select, "fallback", *args, attention_mode="edge")


def test_mixed_precision_requires_a_shared_dtype():
    i32 = "torch.int32"
    for dtype in ("torch.float32", "torch.float16", "torch.bfloat16"):
        args = (
            DispatchTensor((3,), i32),
            DispatchTensor((4,), i32),
            DispatchTensor((2,), dtype),
            DispatchTensor((4,), i32),
            DispatchTensor((4,), i32),
            DispatchTensor((4,), i32),
            DispatchTensor((3,), dtype),
            DispatchTensor((3, 2, 8), dtype),
            DispatchTensor((4, 2), dtype),
        )
        assert supports(
            *args, max_edge_size=2, max_node_degree=2, structure_validated=True
        )
    mismatched = list(args)
    mismatched[-1] = DispatchTensor((4, 2), "torch.float32")
    assert not supports(
        *mismatched, max_edge_size=2, max_node_degree=2, structure_validated=True
    )
