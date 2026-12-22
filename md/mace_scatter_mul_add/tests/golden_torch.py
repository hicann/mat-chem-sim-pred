# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
golden_torch.py — mace_scatter_mul_add 的纯 torch golden 实现（精度对照基准）

语义 = MACE 消息传递链（e3nn conv_tp 4 条 uvu 指令 + scatter_sum），由独立 golden
和真实 checkpoint/合成随机张量交叉校验；公开契约见 ../README.md：

  forward（块主序 mul_ir 布局，无归一化因子）:
      mji[e, off_B + u*d_B + m] = x[e,u] * w[e, 96B+u] * y[e, yoff_B+m]
      out[dst, :] += mji[e, :]  for e with receiver(e) == dst
  backward:
      gmsg[e,:]   = grad_out[receiver[e], :]
      grad_w[e, 96B+u]     = sum_m gmsg[e, off_B+u*d_B+m] * x[e,u] * y[e, yoff_B+m]
      grad_y[e, yoff_B+m]  = sum_u  gmsg[e, off_B+u*d_B+m] * x[e,u] * w[e, 96B+u]
      gxe[e,u]            = sum_{B,m} gmsg[e, off_B+u*d_B+m] * w[e, 96B+u] * y[e, yoff_B+m]
      grad_node_feats[s,u] = sum_{e: sender(e)==s} gxe[e,u]

  块表（B: d_B, off_B, yoff_B）: 0:(1,0,0) 1:(3,96,1) 2:(5,384,4) 3:(7,864,9)
  x = node_feats[sender] （本 golden 接口收未 gather 的 node_feats [N,96] + edge_index，
  与算子签名一致；gather 在 golden 内做）

只依赖标准 torch 算子（CPU / NPU 均可跑），供 scripts/test_torch.py 与 Reviewer 的
op-vs-golden fuzz 使用。backward 的实现刻意用"分块显式外积 + index_add"（而非 einsum），
求和顺序与 kernel 计划分段归约一致，让噪声口径可解释。

自检入口（CPU，验证本文件与真实 e3nn conv_tp/autograd 一致）:
    python md/mace_scatter_mul_add/tests/golden_torch.py
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple, Tuple

import torch

LOGGER = logging.getLogger(__name__)

# ---- 形状常量（MACE-OFF23_small 实测锁定，算子同款常量） ----
NUM_U = 96  # node_feats 通道数（uvu 的 u）
NUM_L = 16  # edge_attrs 扁平球谐维度（l<=3: 1+3+5+7）
NUM_BLOCKS = 4
BLOCK_DIMS = (1, 3, 5, 7)  # d_B
BLOCK_OFFS = (0, 96, 384, 864)  # off_B：mji/out 行内块偏移
YBLOCK_OFFS = (0, 1, 4, 9)  # yoff_B：edge_attrs 行内块偏移
W_STRIDE = 384  # tp_w 行宽 = 4 x 96
OUT_DIM = 1536  # out 行宽 = sum(96*d_B)


class BlockLayout(NamedTuple):
    dim: int
    out_off: int
    yoff: int
    weight_begin: int
    weight_end: int
    y_end: int
    out_end: int


def _block_views(edge_attrs, tp_weights, block):
    dim = BLOCK_DIMS[block]
    out_off = BLOCK_OFFS[block]
    yoff = YBLOCK_OFFS[block]
    layout = BlockLayout(
        dim=dim,
        out_off=out_off,
        yoff=yoff,
        weight_begin=NUM_U * block,
        weight_end=NUM_U * (block + 1),
        y_end=yoff + dim,
        out_end=out_off + NUM_U * dim,
    )
    weights = tp_weights[:, slice(layout.weight_begin, layout.weight_end)]
    attrs = edge_attrs[:, slice(layout.yoff, layout.y_end)]
    return layout, weights, attrs


def _check_inputs(node_feats, edge_attrs, tp_weights, edge_index):
    n = node_feats.shape[0]
    e = edge_attrs.shape[0]
    if tuple(node_feats.shape) != (n, NUM_U):
        raise ValueError(
            f"node_feats must be [N,{NUM_U}], got {tuple(node_feats.shape)}"
        )
    if tuple(edge_attrs.shape) != (e, NUM_L):
        raise ValueError(
            f"edge_attrs must be [E,{NUM_L}], got {tuple(edge_attrs.shape)}"
        )
    if tuple(tp_weights.shape) != (e, W_STRIDE):
        raise ValueError(
            f"tp_weights must be [E,{W_STRIDE}], got {tuple(tp_weights.shape)}"
        )
    if tuple(edge_index.shape) != (2, e):
        raise ValueError(f"edge_index must be [2,E], got {tuple(edge_index.shape)}")
    if edge_index.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"edge_index dtype {edge_index.dtype} not supported")
    if node_feats.dtype != edge_attrs.dtype or node_feats.dtype != tp_weights.dtype:
        raise ValueError("node_feats / edge_attrs / tp_weights dtype mismatch")


def golden_scatter_mul_add(
    node_feats: torch.Tensor,
    edge_attrs: torch.Tensor,
    tp_weights: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """纯 torch golden forward。

    Args:
        node_feats: (N, 96) fp32（未 gather；kernel 内做 gather）
        edge_attrs: (E, 16) fp32 扁平球谐
        tp_weights: (E, 384) fp32
        edge_index: (2, E) int64/int32（[0]=sender, [1]=receiver）

    Returns:
        out: (N, 1536) fp32，零初始化，块主序 mul_ir（喂 e3nn o3.Linear 的原生布局）
    """
    _check_inputs(node_feats, edge_attrs, tp_weights, edge_index)
    n = node_feats.shape[0]
    e = edge_attrs.shape[0]
    device = node_feats.device
    out = torch.zeros((n, OUT_DIM), dtype=node_feats.dtype, device=device)
    if e == 0:
        return out
    sender = edge_index[0].long()
    receiver = edge_index[1].long()
    x = node_feats[sender]  # [E, 96]（golden 里的 gather）
    for b in range(NUM_BLOCKS):
        layout, wb, yb = _block_views(edge_attrs, tp_weights, b)
        term = x[:, :, None] * wb[:, :, None] * yb[:, None, :]  # [E, 96, d]
        mji_b = term.reshape(e, NUM_U * layout.dim)  # 块内保持 [u][m] 的 u 主序
        out[:, slice(layout.out_off, layout.out_end)].index_add_(0, receiver, mji_b)
    return out


def golden_scatter_mul_add_backward(
    grad_out: torch.Tensor,
    node_feats: torch.Tensor,
    edge_attrs: torch.Tensor,
    tp_weights: torch.Tensor,
    edge_index: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 torch golden backward（手写 adjoint，对应算子 backward 契约）。

    Returns:
        (grad_node_feats [N,96], grad_tp_weights [E,384], grad_edge_attrs [E,16])
    """
    _check_inputs(node_feats, edge_attrs, tp_weights, edge_index)
    n = node_feats.shape[0]
    e = edge_attrs.shape[0]
    device = node_feats.device
    sender = edge_index[0].long()
    receiver = edge_index[1].long()
    grad_node_feats = torch.zeros((n, NUM_U), dtype=node_feats.dtype, device=device)
    grad_tp_weights = torch.zeros((e, W_STRIDE), dtype=node_feats.dtype, device=device)
    grad_edge_attrs = torch.zeros((e, NUM_L), dtype=node_feats.dtype, device=device)
    if e == 0:
        return grad_node_feats, grad_tp_weights, grad_edge_attrs

    x = node_feats[sender]  # [E, 96]
    gmsg = grad_out[receiver]  # [E, 1536]（gmsg[e] = grad_out[rcv(e)]）
    gxe = torch.zeros((e, NUM_U), dtype=node_feats.dtype, device=device)
    for b in range(NUM_BLOCKS):
        layout, wb, yb = _block_views(edge_attrs, tp_weights, b)
        gb = gmsg[:, slice(layout.out_off, layout.out_end)].view(e, NUM_U, layout.dim)
        xw = x * wb  # [E, 96]
        # 对 m 归约，写入当前块的权重梯度。
        grad_tp_weights[:, slice(layout.weight_begin, layout.weight_end)] = (
            gb * x[:, :, None] * yb[:, None, :]
        ).sum(-1)
        # 对 u 归约，写入当前块的边属性梯度。
        grad_edge_attrs[:, slice(layout.yoff, layout.y_end)] = (
            gb * xw[:, :, None]
        ).sum(1)
        # 累加发送端特征梯度；这里不再次乘发送端特征。
        gxe += (gb * wb[:, :, None] * yb[:, None, :]).sum(-1)
    # 最后按发送端聚合边特征梯度。
    grad_node_feats.index_add_(0, sender, gxe)
    return grad_node_feats, grad_tp_weights, grad_edge_attrs


# ---------------------------------------------------------------------------
# 精度统计（ops 精度标准口径：MERE / MARE / max_abs）
# ---------------------------------------------------------------------------


def error_stats(ref: torch.Tensor, got: torch.Tensor) -> dict:
    ref = ref.detach().float()
    got = got.detach().float()
    diff = (ref - got).abs()
    denom = ref.abs()
    max_abs = diff.max().item()
    mere = (diff / denom.clamp_min(1e-12)).max().item() if ref.numel() else 0.0
    mare = (
        ((diff / denom.clamp_min(1e-12)).sum() / max(ref.numel(), 1)).item()
        if ref.numel()
        else 0.0
    )
    return {"max_abs": max_abs, "mere": mere, "mare": mare}


# ---------------------------------------------------------------------------
# 自检：golden vs 真实 e3nn conv_tp + autograd（CPU，真实 checkpoint 权重无关，
# 用随机张量 + checkpoint 的 conv_tp 模块本体）
# ---------------------------------------------------------------------------


def _load_e3nn_tp(model_path: str):
    import warnings

    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mace.calculators import MACECalculator

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = MACECalculator(
                model_paths=[model_path], device="cpu", default_dtype="float32"
            )
    return calc.models[0].interactions[0].conv_tp


def _run_e3nn_case(tp, iteration, worst):
    n, e = 37 + 13 * iteration, 300 + 111 * iteration
    g = torch.Generator().manual_seed(100 + iteration)
    nf = torch.randn(n, NUM_U, generator=g, requires_grad=True)
    ea = torch.randn(e, NUM_L, generator=g, requires_grad=True)
    w = torch.randn(e, W_STRIDE, generator=g, requires_grad=True)
    snd = torch.randint(0, n, (e,), generator=g)
    rcv = torch.randint(0, n, (e,), generator=g)
    ei = torch.stack((snd, rcv))
    # eager 参考链保持 gather、conv_tp、scatter 的原始顺序。
    mji = tp(nf[snd], ea, w)
    ref = torch.zeros(n, OUT_DIM)
    ref.index_add_(0, rcv, mji)
    got = golden_scatter_mul_add(nf, ea, w, ei)
    worst["fwd"] = max(worst["fwd"], (ref - got).abs().max().item())
    go = torch.randn(n, OUT_DIM, generator=g)
    ref.backward(go)
    gnf, gw, gy = golden_scatter_mul_add_backward(go, nf, ea, w, ei)
    worst["gnf"] = max(worst["gnf"], (gnf - nf.grad).abs().max().item())
    worst["gw"] = max(worst["gw"], (gw - w.grad).abs().max().item())
    worst["gy"] = max(worst["gy"], (gy - ea.grad).abs().max().item())
    nf.grad = ea.grad = w.grad = None


def _check_e3nn_errors(worst):
    forward_error = worst.get("fwd")
    if forward_error is None or not math.isclose(
        forward_error, 0.0, rel_tol=0.0, abs_tol=0.0
    ):
        raise RuntimeError("forward golden must match e3nn bit-exact")
    for key in ("gnf", "gw", "gy"):
        drift = worst.get(key)
        if drift is None or not math.isfinite(drift) or drift >= 1e-4:
            raise RuntimeError(
                f"{key} golden drifted beyond fp32 reorder noise: {drift}"
            )


def _verify_against_e3nn(model_path: str, iters: int = 4) -> None:
    tp = _load_e3nn_tp(model_path)
    LOGGER.info(
        "conv_tp: %s x %s -> %s, weight_numel=%s",
        tp.irreps_in1,
        tp.irreps_in2,
        tp.irreps_out,
        tp.weight_numel,
    )
    worst = {"fwd": 0.0, "gnf": 0.0, "gw": 0.0, "gy": 0.0}
    for iteration in range(iters):
        _run_e3nn_case(tp, iteration, worst)
    LOGGER.info(
        "golden vs e3nn+autograd over %s fuzz rounds (fp32 求和重排序噪声口径): %s",
        iters,
        worst,
    )
    _check_e3nn_errors(worst)
    LOGGER.info("SELF-CHECK PASS")


if __name__ == "__main__":
    import os
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    _adapt_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    _model = os.path.join(_adapt_root, "models", "MACE-OFF23_small.model")
    if not os.path.exists(_model):
        LOGGER.info("model not found: %s; skipping e3nn cross-check", _model)
    else:
        _verify_against_e3nn(_model)
