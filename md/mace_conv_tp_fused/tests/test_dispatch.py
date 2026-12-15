# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Guards of the fused conv_tp dispatch policy.

``GEOMETRY`` holds the edge count, ``dim_in1``, ``dim_out``, the path count, the edge-attribute
width and ``n_idx`` of the plan under test.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[1] / "integration" / "dispatch.py"
SPEC = importlib.util.spec_from_file_location("mace_conv_tp_fused_dispatch", PATH)
DISPATCH = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(DISPATCH)

GEOMETRY = (800, 512, 512, 2, 10, 4808)


class Tensor:
    def __init__(self, shape, dtype="torch.float32", device="npu", contiguous=True):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = type("Device", (), {"type": device})()
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


def inputs(**overrides):
    x = Tensor((800, 512))
    y = Tensor((800, 10))
    w = Tensor((800, 2, 128))
    tensors = {"x": x, "y": y, "w": w}
    tensors.update(overrides)
    return tensors["x"], tensors["y"], tensors["w"]


def test_validated_plan_and_matching_tensors_use_the_fused_path():
    assert DISPATCH.supports(*inputs(), GEOMETRY, plan_validated=True)


def test_unvalidated_plan_falls_back():
    assert not DISPATCH.supports(*inputs(), GEOMETRY)


def test_non_npu_or_non_contiguous_or_wrong_dtype_falls_back():
    assert not DISPATCH.supports(
        *inputs(y=Tensor((800, 10), device="cpu")), GEOMETRY, plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(x=Tensor((800, 512), contiguous=False)), GEOMETRY, plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(w=Tensor((800, 2, 128), dtype="torch.float64")),
        GEOMETRY,
        plan_validated=True,
    )


def test_shape_or_size_mismatch_falls_back():
    assert not DISPATCH.supports(
        *inputs(), (801, 512, 512, 2, 10, 4808), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(y=Tensor((800, 9))), GEOMETRY, plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(w=Tensor((800, 3, 128))), GEOMETRY, plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(w=Tensor((800, 2, 64))), GEOMETRY, plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(), (0, 512, 512, 2, 10, 4808), plan_validated=True
    )
    assert not DISPATCH.supports(
        *inputs(), (800, 512, 512, 2, 10, 4807), plan_validated=True
    )


def test_dispatch_runs_the_chosen_call():
    calls = []
    DISPATCH.dispatch(
        lambda: calls.append("fused"),
        lambda: calls.append("eager"),
        *inputs(),
        GEOMETRY,
        plan_validated=True,
    )
    DISPATCH.dispatch(
        lambda: calls.append("fused"),
        lambda: calls.append("eager"),
        *inputs(),
        GEOMETRY,
    )
    assert calls == ["fused", "eager"]
