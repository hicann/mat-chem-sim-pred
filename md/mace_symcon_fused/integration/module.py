# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Drop-in replacement for MACE's ``SymmetricContraction`` (pure torch fallback) on NPU.

MACE (MIT, https://github.com/ACEsuit/mace) defines the U matrices and the weights this operator
reads; nothing is copied. The fused path replaces the torch fallback of an
``EquivariantProductBasisBlock.symmetric_contractions`` module.
"""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import torch

from .dispatch import supports as plan_supports
from .torch_binding import mace_symcon_fused_backward, mace_symcon_fused_forward

logger = logging.getLogger(__name__)
_REFERENCE = None


def _reference():
    global _REFERENCE
    if _REFERENCE is None:
        path = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
        spec = importlib.util.spec_from_file_location(
            "mace_symcon_fused_reference", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _REFERENCE = module
    return _REFERENCE


def plan_from_contraction(contraction):
    """Coefficient tensor of one MACE ``Contraction``: ``(a, d_out, n_elem)`` with ``a`` on the CPU."""
    if int(contraction.correlation) != 3:
        raise ValueError("only correlation 3 is supported")
    buffers = dict(contraction.named_buffers())
    u = []
    for nu in (1, 2, 3):
        buf = buffers[f"U_matrix_{nu}"].detach().cpu().double().numpy()
        u.append(buf)
    weights = []
    for w in (contraction.weights[1], contraction.weights[0], contraction.weights_max):
        weights.append(w.detach().cpu().double().numpy())
    plan = _reference().build_plan(*u, *weights)
    a = np.ascontiguousarray(plan.a, dtype=np.float32)
    return torch.from_numpy(a), plan.d_out, plan.n_elem


def _sort_by_element(node_attrs, n_elem):
    """Order, inverse order and element offsets of the rows of one one-hot node_attrs tensor."""
    element = node_attrs.argmax(-1)
    order = torch.argsort(element, stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(node_attrs.shape[0], device=node_attrs.device)
    counts = torch.bincount(element, minlength=n_elem)
    zeros = torch.zeros(1, dtype=torch.long, device=node_attrs.device)
    eoff = torch.cat([zeros, counts.cumsum(0)]).to(torch.int32)
    return order, inverse, eoff


class _SymconFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plans, order, inverse, eoff):
        xt = torch.index_select(x, 0, order).permute(2, 0, 1).contiguous()
        outs = [mace_symcon_fused_forward(xt, eoff, a) for a, _, _ in plans]
        stacked = torch.cat(
            [o.permute(0, 2, 1).reshape(x.shape[0], -1) for o in outs], dim=1
        )
        ctx.save_for_backward(xt, eoff, order, inverse)
        ctx.plans = plans
        return torch.index_select(stacked, 0, inverse)

    @staticmethod
    def backward(ctx, grad_out):
        xt, eoff, order, inverse = ctx.saved_tensors
        rows = xt.shape[1]
        sorted_grad = torch.index_select(grad_out, 0, order).contiguous()
        grad_xt, col = None, 0
        for a, d_out, _ in ctx.plans:
            stop = col + 128 * d_out
            block = (
                sorted_grad[:, col:stop]
                .reshape(rows, 128, d_out)
                .permute(0, 2, 1)
                .contiguous()
            )
            col = stop
            part = mace_symcon_fused_backward(xt, block, eoff, a)
            grad_xt = part if grad_xt is None else grad_xt + part
        return (
            torch.index_select(grad_xt.permute(1, 2, 0), 0, inverse).contiguous(),
            None,
            None,
            None,
            None,
        )


class FusedSymcon(torch.nn.Module):
    """Runs the fused kernels for one ``SymmetricContraction``; ``forward(x, y)`` matches MACE."""

    def __init__(self, sc, device):
        super().__init__()
        self.plans = []
        for contraction in sc.contractions:
            a, d_out, n_elem = plan_from_contraction(contraction)
            self.plans.append((a.to(device).contiguous(), d_out, n_elem))
        self.irreps_in, self.irreps_out = sc.irreps_in, sc.irreps_out

    def forward(self, x, y):
        xt = x.permute(2, 0, 1).contiguous()
        # sorted once per forward and kept on the graph for the backward pass
        order, inverse, eoff = _sort_by_element(y, self.plans[0][2])
        if plan_supports(xt, eoff, self.plans[0][0], plan_validated=True):
            return _SymconFn.apply(x, self.plans, order, inverse, eoff)
        raise TypeError(
            "fused symmetric contraction needs contiguous float32 NPU tensors matching the plan"
        )


def fused_symcon(sc, device):
    """Return a :class:`FusedSymcon` for a MACE ``SymmetricContraction``, or ``None``."""
    try:
        return FusedSymcon(sc, device)
    except (ValueError, ImportError, KeyError) as exc:
        logger.info(
            "[mace_symcon_fused] plan not supported, keeping the torch fallback: %s",
            exc,
        )
        return None


def replace_symcons(model, device):
    """Replace every ``EquivariantProductBasisBlock.symmetric_contractions``; returns the count."""
    replaced = 0
    for module in model.modules():
        if module.__class__.__name__ != "EquivariantProductBasisBlock":
            continue
        if not hasattr(module, "symmetric_contractions"):
            continue
        fused = fused_symcon(module.symmetric_contractions, device)
        if fused is not None:
            module.symmetric_contractions = fused
            replaced += 1
    return replaced
