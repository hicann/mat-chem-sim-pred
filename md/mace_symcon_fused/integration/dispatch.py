# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Guarded dispatch policy for the fused symmetric contraction."""

MONOMIALS = 968
TILE = 8
CHANNELS = 128
COMPONENTS = 16
MAX_ELEM = 63


def supports(xt, eoff, a, *, plan_validated=False):
    """Whether the fused kernels may replace the torch fallback for these inputs.

    ``xt`` is ``[16, rows, 128]`` float32, ``eoff`` ``[n_elem + 1]`` int32 and ``a``
    ``[n_elem, d_out, 968, 8, 128]`` float32; ``plan_validated`` says the coefficients were built
    for exactly this contraction.
    """
    tensors = (xt, eoff, a)
    n_elem = a.shape[0] if a.ndim == 5 else 0
    d_out = a.shape[1] if a.ndim == 5 else 0
    return (
        plan_validated
        and all(tensor.device.type == "npu" for tensor in tensors)
        and all(tensor.is_contiguous() for tensor in tensors)
        and str(xt.dtype) == "torch.float32"
        and str(a.dtype) == "torch.float32"
        and str(eoff.dtype) == "torch.int32"
        and xt.ndim == 3
        and xt.shape[0] == COMPONENTS
        and xt.shape[1] > 0
        and xt.shape[2] == CHANNELS
        and a.ndim == 5
        and a.shape[2:] == (MONOMIALS, TILE, CHANNELS)
        and 0 < n_elem <= MAX_ELEM
        and d_out in (1, 3)
        and eoff.ndim == 1
        and eoff.numel() == n_elem + 1
    )


def dispatch(custom_call, fallback, xt, eoff, a, *, plan_validated=False):
    """Run ``custom_call`` when the fused path is proven, otherwise ``fallback``."""
    if supports(xt, eoff, a, plan_validated=plan_validated):
        return custom_call()
    return fallback()
