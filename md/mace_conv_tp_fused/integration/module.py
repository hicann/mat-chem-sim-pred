# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Drop-in replacement for an e3nn ``TensorProduct`` (uvu, external weights) on NPU."""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import torch

from .dispatch import supports as plan_supports
from .e3nn_adapter import spec_from_e3nn
from .torch_binding import mace_conv_tp_fused_backward, mace_conv_tp_fused_forward

logger = logging.getLogger(__name__)
_REFERENCE = None


def _reference():
    global _REFERENCE
    if _REFERENCE is None:
        path = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
        spec = importlib.util.spec_from_file_location(
            "mace_conv_tp_fused_reference", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _REFERENCE = module
    return _REFERENCE


class _FusedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, module):
        yt = y @ module.contraction
        ctx.save_for_backward(x, y, w)
        ctx.module = module
        return module.forward_op(x, yt, w)

    @staticmethod
    def backward(ctx, grad_out):
        x, y, w = ctx.saved_tensors
        module = ctx.module
        yt = y @ module.contraction
        grad_x, grad_w, grad_yt = module.backward_op(grad_out.contiguous(), x, yt, w)
        grad_y = grad_yt @ module.contraction.t().contiguous()
        return grad_x, grad_y, grad_w, None


class FusedConvTP(torch.nn.Module):
    """Runs the fused kernels for one plan; ``forward(x, y, weights)`` matches e3nn's signature."""

    def __init__(self, plan, device):
        super().__init__()
        self.plan = plan
        contraction = np.ascontiguousarray(plan.contraction, dtype=np.float32)
        self.contraction = torch.from_numpy(contraction).to(device)
        self.plan_device = torch.from_numpy(plan.plan.view(np.int32).copy()).to(device)
        self.idx_device = torch.from_numpy(plan.idx.view(np.int32).copy()).to(device)

    def forward(self, x, y, weights):
        num_edges = y.shape[0]
        w = weights.reshape(num_edges, self.plan.n_paths, 128)
        # x, y and w are the e3nn inputs: y is the edge attributes (dim_in2 wide), not yt
        geometry = (
            num_edges,
            self.plan.dim_in1,
            self.plan.dim_out,
            self.plan.n_paths,
            self.plan.dim_in2,
            int(self.plan.idx.size),
        )
        if plan_supports(x, y, w, geometry, plan_validated=True):
            x, y, w = x.contiguous(), y.contiguous(), w.contiguous()
            return _FusedFn.apply(x, y, w, self)
        raise TypeError(
            "fused conv_tp needs contiguous float32 NPU tensors matching the plan"
        )

    def forward_op(self, x, yt, w):
        return mace_conv_tp_fused_forward(
            x, yt, w, self.plan_device, self.idx_device, self.plan.dim_out
        )

    def backward_op(self, grad_out, x, yt, w):
        return mace_conv_tp_fused_backward(
            grad_out, x, yt, w, self.plan_device, self.idx_device
        )


def fused_conv_tp(tp, device):
    """Return a :class:`FusedConvTP` for an e3nn ``TensorProduct``, or ``None`` when unsupported."""
    try:
        plan = _reference().build_plan(*spec_from_e3nn(tp))
    except (ValueError, ImportError) as exc:
        logger.info("[mace_conv_tp_fused] plan not supported, keeping e3nn: %s", exc)
        return None
    return FusedConvTP(plan, device)


def replace_conv_tps(model, device):
    """Replace every ``conv_tp`` child of ``model`` by the fused kernels; returns the count."""
    replaced = 0
    for parent in model.modules():
        for name, child in parent.named_children():
            if name != "conv_tp" or not hasattr(child, "instructions"):
                continue
            fused = fused_conv_tp(child, device)
            if fused is not None:
                setattr(parent, name, fused)
                replaced += 1
    return replaced
