# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Guards of the fused symmetric contraction dispatch policy.

The tensors under test are ``xt`` ``[16, rows, 128]`` float32, ``eoff`` ``[n_elem + 1]`` int32 and
``a`` ``[n_elem, d_out, 968, 8, 128]`` float32.
"""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[1] / "integration" / "dispatch.py"
SPEC = importlib.util.spec_from_file_location("mace_symcon_fused_dispatch", PATH)
DISPATCH = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(DISPATCH)


class Tensor:
    def __init__(self, shape, dtype="torch.float32", device="npu", contiguous=True):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = type("Device", (), {"type": device})()
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous

    def numel(self):
        size = 1
        for dim in self.shape:
            size *= dim
        return size


def inputs(**overrides):
    tensors = {
        "xt": Tensor((16, 1272, 128)),
        "eoff": Tensor((11,), dtype="torch.int32"),
        "a": Tensor((10, 3, 968, 8, 128)),
    }
    tensors.update(overrides)
    return tensors["xt"], tensors["eoff"], tensors["a"]


def test_validated_plan_and_matching_tensors_use_the_fused_path():
    assert DISPATCH.supports(*inputs(), plan_validated=True)


def test_unvalidated_plan_falls_back():
    assert not DISPATCH.supports(*inputs())


def test_non_npu_or_non_contiguous_or_wrong_dtype_falls_back():
    assert not DISPATCH.supports(
        *inputs(xt=Tensor((16, 1272, 128), device="cpu")), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(a=Tensor((10, 3, 968, 8, 128), contiguous=False)), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(eoff=Tensor((11,), dtype="torch.int64")), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(xt=Tensor((16, 1272, 128), dtype="torch.float64")), plan_validated=True
    )


def test_shape_mismatch_falls_back():
    assert not DISPATCH.supports(*inputs(xt=Tensor((16, 0, 128))), plan_validated=True)
    assert not DISPATCH.supports(
        *inputs(xt=Tensor((8, 1272, 128))), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(a=Tensor((10, 3, 512, 8, 128))), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(
            a=Tensor((64, 3, 968, 8, 128)), eoff=Tensor((65,), dtype="torch.int32")
        ),
        plan_validated=True,
    )
    assert not DISPATCH.supports(
        *inputs(a=Tensor((10, 2, 968, 8, 128))), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(eoff=Tensor((12,), dtype="torch.int32")), plan_validated=True
    )


def test_dispatch_runs_the_chosen_call():
    calls = []
    DISPATCH.dispatch(
        lambda: calls.append("fused"),
        lambda: calls.append("eager"),
        *inputs(),
        plan_validated=True,
    )
    DISPATCH.dispatch(
        lambda: calls.append("fused"), lambda: calls.append("eager"), *inputs()
    )
    assert calls == ["fused", "eager"]
