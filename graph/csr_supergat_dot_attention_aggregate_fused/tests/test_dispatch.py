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


def test_guarded_dispatch_and_fallback():
    args = (
        DispatchTensor((3,), "torch.int32"),
        DispatchTensor((4,), "torch.int32"),
        DispatchTensor((2, 2, 8), "torch.float32"),
    )
    assert supports(*args, max_segment_size=2, csr_validated=True)
    select = partial(dispatch, max_segment_size=2, csr_validated=True)
    assert_dispatch(select, "custom", *args)
    assert_dispatch(select, "fallback", *args, max_segment_size=513)


def test_mixed_precision_and_training_policy():
    for dtype in ("torch.float32", "torch.float16", "torch.bfloat16"):
        args = (
            DispatchTensor((3,), "torch.int32"),
            DispatchTensor((4,), "torch.int32"),
            DispatchTensor((2, 2, 8), dtype),
        )
        assert supports(*args, max_segment_size=2, csr_validated=True)
        args[-1].requires_grad = True
        assert supports(*args, max_segment_size=2, training=True, csr_validated=True)
