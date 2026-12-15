# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Guarded dispatch policy for the fused MACE conv_tp."""


def supports(x, y, w, geometry, *, plan_validated=False):
    """Whether the fused kernels may replace the eager tensor product for these inputs.

    ``geometry`` is ``(num_edges, dim_in1, dim_out, n_paths, edge_width, n_idx)`` as taken from the
    plan (``edge_width`` is ``dim_in2``, the width of the edge attributes ``y``);
    ``plan_validated`` says the plan was built for exactly this tensor product.
    """
    num_edges, dim_in1, dim_out, n_paths, yt_len, n_idx = geometry
    tensors = (x, y, w)
    return (
        plan_validated
        and all(tensor.device.type == "npu" for tensor in tensors)
        and all(tensor.is_contiguous() for tensor in tensors)
        and all(str(tensor.dtype) == "torch.float32" for tensor in tensors)
        and all(tensor.ndim == 2 for tensor in (x, y))
        and w.ndim == 3
        and 0 < num_edges <= 2_147_483_647
        and num_edges == y.shape[0] == w.shape[0]
        and x.shape[0] == num_edges
        and x.shape[1] == dim_in1
        and y.shape[1] == yt_len
        and w.shape[1] == n_paths
        and w.shape[2] == 128
        and 0 < dim_out
        and n_idx % 8 == 0
    )


def dispatch(custom_call, fallback, x, y, w, geometry, *, plan_validated=False):
    """Run ``custom_call`` when the fused path is proven, otherwise ``fallback``."""
    if supports(x, y, w, geometry, plan_validated=plan_validated):
        return custom_call()
    return fallback()
