# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
golden_torch.py — mace_sma_bwd 的纯 torch golden 参考实现（精度对照基准）

语义 = mace_scatter_mul_add 前向（Phase-1 已交付、已过 Reviewer）的 adjoint，
即 MACE 消息链（e3nn conv_tp 4 条 uvu 指令 + scatter_sum）的反传。数学与
`operators/mace_scatter_mul_add/tests/golden_torch.py::golden_scatter_mul_add_backward`
逐项一致（Phase-1 已对真实 checkpoint 的 e3nn autograd 数值锁定：forward 0.0、
三梯度 fp32 求和重排序噪声级）；本文件把同一数学按 mace_sma_bwd 的算子契约
独立成文件，供 Architect/Developer/Reviewer 三方共用（自包含，不跨算子目录 import）。

  backward（块表 B: d_B, off_B, yoff_B → 0:(1,0,0) 1:(3,96,1) 2:(5,384,4) 3:(7,864,9)）:
      gmsg[e,:]             = grad_out[receiver[e], :]                        # gather [E,1536]
      grad_w[e, 96B+u]      = Σ_{m∈B} gmsg[e, off_B+u·d_B+m] · x[snd(e),u] · y[e, yoff_B+m]
      grad_y[e, yoff_B+m]   = Σ_u     gmsg[e, off_B+u·d_B+m] · x[snd(e),u] · w[e, 96B+u]
      gxe[e,u]              = Σ_{B,m}  gmsg[e, off_B+u·d_B+m] · w[e, 96B+u]  · y[e, yoff_B+m]   # 无 x 因子
      grad_node_feats[s,u]  = Σ_{e: snd(e)=s} gxe[e,u]                         # sender 分段归约

  平面记法（与 kernel 设计一致，p = yoff_B + m，0..15）:
      gT[p][u] = gmsg[e, off_B + u·d_B + m]      —— 16 平面 × 96 lane（转置 = kernel 的 invPerm Gather）
      s1_B[u]  = Σ_m gT[yoff_B+m][u] · y[e,m]    —— kernel 的每平面 Axpy 累加
      grad_w 切片 = s1_B ⊙ x；gxe = Σ_B s1_B ⊙ w_B；grad_y[p] = Σ_u gT[p][u] · (x ⊙ w_B)[u]

  求和序刻意用"分块显式外积 + index_add"（不用 einsum/bmm），与 kernel 计划
  的分段归约顺序同构（块序/Σ_m 序/段序=边 id 升序；gxe 的 w 乘法位置结合律
  与 kernel 不同——golden 把 w 乘进内积项、kernel 在 m-和后乘，数学等价、
  fp32 噪声级差异，LOW-3 口径），fp32 噪声口径可解释：
      grad_w: Σ_m 升序（= kernel Axpy 平面序）
      grad_y: Σ_u 升序（kernel AR-ReduceSum 树序，同为结合律噪声）
      gxe:    块序 B 升序 + 块内 Σ_m 升序（= kernel s1/gxe 累加序）
      gnf:    index_add_ 沿边序（kernel sender-CSR 段序 = 边 id 升序；生产邻表
              sender 有序时两者同序）

只依赖标准 torch 算子（CPU / NPU 均可跑；fp64 变体仅 CPU）。供
scripts/test_torch.py 与 Reviewer 的 op-vs-golden fuzz 使用。

自检入口（CPU，验证本文件与真实 e3nn conv_tp/autograd 一致）:
    python md/mace_sma_bwd/tests/golden_torch.py
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch

# ---- 形状常量（MACE-OFF23_small 实测锁定，与算子同款常量） ----
NUM_U = 96  # node_feats 通道数（uvu 的 u）
NUM_L = 16  # edge_attrs 扁平球谐维度（l<=3: 1+3+5+7）
NUM_BLOCKS = 4
BLOCK_DIMS = (1, 3, 5, 7)  # d_B
BLOCK_OFFS = (0, 96, 384, 864)  # off_B：mji/out 行内块偏移
YBLOCK_OFFS = (0, 1, 4, 9)  # yoff_B：edge_attrs 行内块偏移
W_STRIDE = 384  # tp_w 行宽 = 4 x 96
OUT_DIM = 1536  # out/grad_out 行宽 = sum(96*d_B)
LOGGER = logging.getLogger(__name__)


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _check_inputs(grad_out, node_feats, edge_attrs, tp_weights, edge_index):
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
    if tuple(grad_out.shape) != (n, OUT_DIM):
        raise ValueError(f"grad_out must be [N,{OUT_DIM}], got {tuple(grad_out.shape)}")
    if edge_index.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"edge_index dtype {edge_index.dtype} not supported")
    if (
        node_feats.dtype != edge_attrs.dtype
        or node_feats.dtype != tp_weights.dtype
        or node_feats.dtype != grad_out.dtype
    ):
        raise ValueError(
            "node_feats / edge_attrs / tp_weights / grad_out dtype mismatch"
        )


def _accumulate_block_gradients(
    gmsg, x, edge_attrs, tp_weights, grad_tp_weights, grad_edge_attrs, gxe
):
    e = gmsg.shape[0]
    for b in range(NUM_BLOCKS):
        d = BLOCK_DIMS[b]
        off = BLOCK_OFFS[b]
        yoff = YBLOCK_OFFS[b]
        weight_slice = slice(NUM_U * b, NUM_U * (b + 1))
        attr_slice = slice(yoff, yoff + d)
        wb = tp_weights[:, weight_slice]
        yb = edge_attrs[:, attr_slice]
        gb = gmsg[:, slice(off, off + NUM_U * d)].view(e, NUM_U, d)
        xw = x * wb
        # 按块累计权重梯度，保持属性维度的求和顺序。
        grad_tp_weights[:, weight_slice] = (gb * x[:, :, None] * yb[:, None, :]).sum(-1)
        # 对每个属性平面归约全部通道，得到边属性梯度。
        grad_edge_attrs[:, attr_slice] = (gb * xw[:, :, None]).sum(1)
        # 更新不含节点特征因子的 sender 中间梯度。
        gxe += (gb * wb[:, :, None] * yb[:, None, :]).sum(-1)


def golden_mace_sma_bwd(
    grad_out: torch.Tensor,
    node_feats: torch.Tensor,
    edge_attrs: torch.Tensor,
    tp_weights: torch.Tensor,
    edge_index: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 torch golden backward（f32 口径，数学参考基准）。

    Args:
        grad_out:    (N, 1536) fp32 —— mace_scatter_mul_add 输出 out 的上游梯度 dL/dout
        node_feats:  (N, 96)   fp32（未 gather；gather 在 golden 内做，与算子签名一致）
        edge_attrs:  (E, 16)   fp32 扁平球谐
        tp_weights:  (E, 384)  fp32
        edge_index:  (2, E)    int64/int32（[0]=sender, [1]=receiver）

    Returns:
        (grad_node_feats [N,96], grad_tp_weights [E,384], grad_edge_attrs [E,16])
    """
    _check_inputs(grad_out, node_feats, edge_attrs, tp_weights, edge_index)
    n = node_feats.shape[0]
    e = edge_attrs.shape[0]
    device = node_feats.device
    dtype = node_feats.dtype
    grad_node_feats = torch.zeros((n, NUM_U), dtype=dtype, device=device)
    grad_tp_weights = torch.zeros((e, W_STRIDE), dtype=dtype, device=device)
    grad_edge_attrs = torch.zeros((e, NUM_L), dtype=dtype, device=device)
    if e == 0:
        return grad_node_feats, grad_tp_weights, grad_edge_attrs

    sender = edge_index[0].long()
    receiver = edge_index[1].long()
    x = node_feats[sender]  # [E, 96]
    gmsg = grad_out[receiver]  # [E, 1536]
    gxe = torch.zeros((e, NUM_U), dtype=dtype, device=device)
    _accumulate_block_gradients(
        gmsg, x, edge_attrs, tp_weights, grad_tp_weights, grad_edge_attrs, gxe
    )
    # 按 sender 将中间梯度归约到节点特征梯度。
    grad_node_feats.index_add_(0, sender, gxe)
    return grad_node_feats, grad_tp_weights, grad_edge_attrs


def golden_mace_sma_bwd_fp64(
    grad_out: torch.Tensor,
    node_feats: torch.Tensor,
    edge_attrs: torch.Tensor,
    tp_weights: torch.Tensor,
    edge_index: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp64 独立参考（真值 + f32 舍入一并覆盖；仅 CPU 跑——NPU 无 fp64）。

    输入按 f32 语义读入后升 fp64 计算，输出 fp64。L1 fuzz 的主参考
    （Phase-1 Reviewer 口径：op f32 vs 本参考，g_rel = max_abs / max(1, max|ref|)）。

    ★ 硬钉 CPU（WALKTHROUGH MED-4 修复）：本函数一律在 CPU 上计算，不做
    `.to(dev)` 回迁——NPU 无原生 fp64，harness 契约 = op 输出 `.cpu()` 后对拍。
    """
    _check_inputs(grad_out, node_feats, edge_attrs, tp_weights, edge_index)
    go64 = grad_out.detach().float().cpu().double()
    nf64 = node_feats.detach().float().cpu().double()
    ea64 = edge_attrs.detach().float().cpu().double()
    w64 = tp_weights.detach().float().cpu().double()
    gnf, gw, gy = golden_mace_sma_bwd(go64, nf64, ea64, w64, edge_index.long().cpu())
    # e == 0 早退路径已在 f32 版本覆盖；这里直接返回（全零张量本就 fp64）
    return gnf, gw, gy


# ---------------------------------------------------------------------------
# 精度统计（ops 精度标准口径：g_rel 主门 / MERE / MARE / max_abs）
# ---------------------------------------------------------------------------


def error_stats(ref: torch.Tensor, got: torch.Tensor) -> dict:
    """ref = 参考真值（建议 fp64）；got = 被测输出。

    g_rel = max_abs / max(1, max|ref|)（全局相对，主门口径——相消近零元的
    逐元素相对误差无意义，见 Phase-1 REVIEW F6）；
    MERE/MARE 的 denom 地板 1e-6·max|ref|（近零元不进相对口径）。
    """
    ref = ref.detach().float()
    got = got.detach().float()
    if ref.numel() == 0:
        return {"max_abs": 0.0, "g_rel": 0.0, "mere": 0.0, "mare": 0.0}
    diff = (ref - got).abs()
    denom = ref.abs()
    scale = max(1.0, denom.max().item()) if ref.numel() else 1.0
    max_abs = diff.max().item()
    rel = diff / denom.clamp_min(1e-6 * scale)
    mere = rel.max().item() if ref.numel() else 0.0
    mare = (rel.sum() / max(ref.numel(), 1)).item() if ref.numel() else 0.0
    return {"max_abs": max_abs, "g_rel": max_abs / scale, "mere": mere, "mare": mare}


# ---------------------------------------------------------------------------
# 自检：golden vs 真实 e3nn conv_tp + autograd（CPU，真实 checkpoint 模块本体）
# ---------------------------------------------------------------------------


def _load_e3nn_calculator(model_path: str):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mace.calculators import MACECalculator

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return MACECalculator(
                model_paths=[model_path], device="cpu", default_dtype="float32"
            )


def _run_e3nn_round(tp, iteration: int, worst: dict) -> None:
    n, e = 37 + 13 * iteration, 300 + 111 * iteration
    g = torch.Generator().manual_seed(100 + iteration)
    nf = torch.randn(n, NUM_U, generator=g, requires_grad=True)
    ea = torch.randn(e, NUM_L, generator=g, requires_grad=True)
    w = torch.randn(e, W_STRIDE, generator=g, requires_grad=True)
    snd = torch.randint(0, n, (e,), generator=g)
    rcv = torch.randint(0, n, (e,), generator=g)
    ei = torch.stack((snd, rcv))
    x = nf[snd]
    mji = tp(x, ea, w)
    ref = torch.zeros(n, OUT_DIM)
    ref.index_add_(0, rcv, mji)
    go = torch.randn(n, OUT_DIM, generator=g)
    ref.backward(go)
    gnf, gw, gy = golden_mace_sma_bwd(go, nf, ea, w, ei)
    worst["gnf"] = max(worst["gnf"], (gnf - nf.grad).abs().max().item())
    worst["gw"] = max(worst["gw"], (gw - w.grad).abs().max().item())
    worst["gy"] = max(worst["gy"], (gy - ea.grad).abs().max().item())
    gnf64, gw64, gy64 = golden_mace_sma_bwd_fp64(go, nf, ea, w, ei)
    worst["fp64"] = max(
        worst["fp64"],
        max(
            (gnf64 - gnf.double()).abs().max().item(),
            (gw64 - gw.double()).abs().max().item(),
            (gy64 - gy.double()).abs().max().item(),
        ),
    )
    nf.grad = ea.grad = w.grad = None


def _check_e3nn_errors(worst: dict) -> None:
    for key in ("gnf", "gw", "gy"):
        value = worst.get(key)
        _require(
            value is not None and value < 1e-4,
            f"{key} golden drifted beyond fp32 reorder noise: {worst}",
        )
    _require(
        worst["fp64"] < 1e-4,
        f"fp64 ref vs f32 golden beyond f32 rounding floor: {worst}",
    )


def _verify_against_e3nn(model_path: str, iters: int = 4) -> None:
    torch.manual_seed(0)
    calc = _load_e3nn_calculator(model_path)
    tp = calc.models[0].interactions[0].conv_tp
    LOGGER.info(
        f"conv_tp: {tp.irreps_in1} x {tp.irreps_in2} -> {tp.irreps_out}, "
        f"weight_numel={tp.weight_numel}"
    )
    worst = {"gnf": 0.0, "gw": 0.0, "gy": 0.0, "fp64": 0.0}
    for iteration in range(iters):
        _run_e3nn_round(tp, iteration, worst)
    LOGGER.info(
        f"golden vs e3nn+autograd over {iters} fuzz rounds (fp32 reorder noise): {worst}"
    )
    _check_e3nn_errors(worst)
    LOGGER.info("SELF-CHECK PASS")


if __name__ == "__main__":
    import os
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    _adapt_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    _model = os.path.join(_adapt_root, "models", "MACE-OFF23_small.model")
    sys.path.insert(0, os.path.join(_adapt_root, "mace"))
    if not os.path.exists(_model):
        LOGGER.info(f"model not found: {_model}; skipping e3nn cross-check")
    else:
        _verify_against_e3nn(_model)
