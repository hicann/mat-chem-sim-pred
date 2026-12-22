# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""golden_torch.py — mace_sc_bwd 的纯 torch golden 参考实现（精度对照基准）

语义 = 稀疏直算反传（SymmetricContraction correlation=3，仅 grad_x）。
CPU 可跑（标准 torch 算子），供 scripts/test_torch.py 与 Reviewer 的 op-vs-golden fuzz 使用。

设计要点：
  - 刻意采用与 Ascend C kernel 相同的链结构（k 主序 nnz 表逐项累加 + Axpy 语义），
    使 op-vs-golden 差异只反映 kernel 实现误差，而不是公式差异
  - 三个梯度分量 T1/T2/T3 独立输出（fuzz 归因用：哪条链出错一目了然）
  - 双真值对照：① 原生 mace SymmetricContraction autograd；② 同结构 fp64 oracle
  - 权重/表构建复用共享纯数学 golden 的 preprocess 语义，表按 k 主序排序 = kernel 确定性归约序

验证记录（2026-12-01，真实 MACE-OFF23_small products.0 权重，CPU）：
  N=64/512/2048 × 3 seed：grad_x vs 原生 autograd rel 7.4e-08/1.27e-07/9.2e-08；
  fp64 oracle rel ~1.2e-07（纯 fp32 重排序噪声）。P0 NPU 探针复测 1.16e-07。
"""

from __future__ import annotations

import logging
import os
from typing import Dict, NamedTuple, Optional, Tuple

os.environ.setdefault(
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1"
)  # e3nn constants.pt（torch 2.12）

import torch

D, K1, K2 = 16, 23, 4
LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# nnz 表（host 侧一次预处理；k 主序 = kernel 确定性归约序）
# ---------------------------------------------------------------------------


def build_sc_bwd_tables(pack: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """u3p/u2p → k 主序 nnz 表（int32/f32，pad 到 8 元素倍数 —— 32B 对齐拷贝纪律）。

    返回: tab_j [P']（j=i*K1+k）、tab_p [P']（p=w*16+v）、tab_v [P'] f32、
          tab2_k [P2']、tab2_p [P2']、tab2_v [P2'] f32（P'/P2' 为 pad 后长度）
    """
    u3p, u2p = pack["u3p"], pack["u2p"]
    nz = torch.nonzero(u3p).cpu()
    k_main = (nz[:, 0] % K1) * 100000 + (nz[:, 0] // K1) * 100 + nz[:, 1]  # k, i, p 序
    nz = nz[torch.argsort(k_main, stable=True)]
    val = u3p.cpu()[nz[:, 0], nz[:, 1]]

    def pad8(t: torch.Tensor) -> torch.Tensor:
        n = (t.numel() + 7) // 8 * 8
        out = torch.zeros(n, dtype=t.dtype)
        out[: t.numel()] = t
        return out

    nz2 = torch.nonzero(u2p).cpu()
    nz2 = nz2[torch.argsort(nz2[:, 0] * 1000 + nz2[:, 1], stable=True)]
    val2 = u2p.cpu()[nz2[:, 0], nz2[:, 1]]
    return {
        "tab_j": pad8(nz[:, 0].to(torch.int32)),
        "tab_p": pad8(nz[:, 1].to(torch.int32)),
        "tab_v": pad8(val),
        "tab2_k": pad8(nz2[:, 0].to(torch.int32)),
        "tab2_p": pad8(nz2[:, 1].to(torch.int32)),
        "tab2_v": pad8(val2),
        "P": int(nz.shape[0]),
        "P2": int(nz2.shape[0]),
    }


def decode_tables(tables: Dict[str, torch.Tensor]):
    """pad 后表 → (i, k, w, v, val) 元组列表（真 P 长度，由 tables["P"] 显式携带）+ u2p 列表。"""
    tj, tp, tv = tables["tab_j"], tables["tab_p"], tables["tab_v"]
    t2k, t2p, t2v = tables["tab2_k"], tables["tab2_p"], tables["tab2_v"]
    p = int(tables.get("P", torch.nonzero(tv).numel()))
    p2 = int(tables.get("P2", torch.nonzero(t2v).numel()))
    entries3 = []
    for e in range(p):
        j, pp, val = int(tj[e]), int(tp[e]), float(tv[e])
        entries3.append((j // K1, j % K1, pp // D, pp % D, val))
    entries2 = []
    for e in range(p2):
        k, pp, val = int(t2k[e]), int(t2p[e]), float(t2v[e])
        entries2.append((k, pp // D, pp % D, val))
    return entries3, entries2


# ---------------------------------------------------------------------------
# golden：稀疏直算三链（与 kernel 同结构）
# ---------------------------------------------------------------------------


def _compute_components(go, x, z1, z2, z3, u1, tables):
    n, c = x.shape[0], x.shape[1]
    m = n * c
    xtc = x.permute(2, 0, 1).reshape(D, m).contiguous()
    z1c = z1.permute(1, 0, 2).reshape(K1, m).contiguous()
    z2c = z2.permute(1, 0, 2).reshape(K2, m).contiguous()
    gor = go.reshape(m).contiguous()
    z3m = z3.reshape(m).contiguous()
    u1v = u1.to(device=xtc.device, dtype=xtc.dtype)

    out2 = torch.zeros(D, m, dtype=xtc.dtype, device=xtc.device)
    t2 = torch.zeros(D, m, dtype=xtc.dtype, device=xtc.device)
    t3 = torch.zeros(D, m, dtype=xtc.dtype, device=xtc.device)
    entries3, entries2 = decode_tables(tables)
    # Keep the same k-major accumulation order as the kernel.
    for i, k, w, v, val in entries3:
        q = gor * z1c[k] * xtc[w] * val
        t2[i] += q * xtc[v]
        t3[v] += q * xtc[i]
        out2[w] += val * (xtc[i] * z1c[k] * xtc[v])
    for k, w, v, val in entries2:
        out2[w] += val * (z2c[k] * xtc[v])
        t3[v] += gor * xtc[w] * z2c[k] * val
    c3 = out2 + u1v[:, None] * z3m[None, :]
    t1 = gor[None, :] * c3
    gxt = t1 + t2 + t3
    return gxt, t1, t2, t3


def _restore_component(tensor, grad_out, dtype, n, c):
    if dtype is not None:
        tensor = tensor.to(grad_out.dtype)
    return tensor.view(D, n, c).permute(1, 0, 2).contiguous()


def golden_sc_bwd_components(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    u3p: torch.Tensor,
    u2p: torch.Tensor,
    u1: torch.Tensor,
    tables: Optional[Dict[str, torch.Tensor]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """mace_sc_bwd 的纯 torch 参考（算子签名同构，链结构与 kernel 一致）。

    Args:
        grad_out [N,96] f32；x [N,96,16]；z1 [N,23,96]；z2 [N,4,96]；z3 [N,96]；u1 [16]
        tables: 可选（缺省时现建）；dtype: 内部精度（fp64 可作 oracle）

    Returns:
        (gxt [N,16,96] (v,c) 主序, T1 [N,16,96], T2 同, T3 同)
        gxt = (T1+T2+T3)；集成层 transpose 回 [N,96,16]
    """
    if x.dim() != 3 or x.shape[1] != 96 or x.shape[2] != D:
        raise ValueError(f"x must be [N,96,16], got {tuple(x.shape)}")
    if tables is None:
        tables = build_sc_bwd_tables({"u3p": u3p, "u2p": u2p})
    if dtype is not None:
        x, z1, z2, z3, u1 = (t.to(dtype) for t in (x, z1, z2, z3, u1))
        go = grad_out.to(dtype)
    else:
        go = grad_out
    n, c = x.shape[0], x.shape[1]
    components = _compute_components(go, x, z1, z2, z3, u1, tables)
    return tuple(_restore_component(t, grad_out, dtype, n, c) for t in components)


def golden_sc_bwd(
    grad_out, x, z1, z2, z3, u3p, u2p, u1, tables=None, dtype=None
) -> torch.Tensor:
    """便捷入口：仅返回 gxt [N,16,96]（= grad_x 的 (v,c) 转置形态）。"""
    return golden_sc_bwd_components(
        grad_out, x, z1, z2, z3, u3p, u2p, u1, tables, dtype
    )[0]


def golden_sc_bwd_gradx(
    grad_out, x, z1, z2, z3, u3p, u2p, u1, tables=None, dtype=None
) -> torch.Tensor:
    """便捷入口：返回 grad_x [N,96,16]（集成层最终布局）。"""
    gxt = golden_sc_bwd(grad_out, x, z1, z2, z3, u3p, u2p, u1, tables, dtype)
    return gxt.transpose(1, 2).contiguous()


# ---------------------------------------------------------------------------
# 终极真值：原生 mace 模块 autograd
# ---------------------------------------------------------------------------


def golden_autograd_gradx(
    grad_out: torch.Tensor, x: torch.Tensor, y: torch.Tensor, contraction
) -> torch.Tensor:
    """autograd 穿真实 mace Contraction.forward（y 为 one-hot 常量）。"""
    xg = x.detach().clone().requires_grad_(True)
    out = contraction(xg, y)
    out.backward(grad_out.expand_as(out).to(out.dtype))
    return xg.grad


# ---------------------------------------------------------------------------
# 自检（CPU 可跑）：三链 vs 原生 autograd + fp64 oracle
# ---------------------------------------------------------------------------


def _build_module(device, real_weights: bool):
    from pathlib import Path

    adapt_root = Path(__file__).resolve().parents[3]
    from e3nn import o3
    from mace.modules.symmetric_contraction import SymmetricContraction

    sc = SymmetricContraction(
        irreps_in=o3.Irreps("96x0e+96x1o+96x2e+96x3o"),
        irreps_out=o3.Irreps("96x0e"),
        correlation=3,
        internal_weights=True,
        shared_weights=True,
        num_elements=10,
    ).to(device)
    if real_weights:
        model_path = os.environ.get(
            "MACE_MODEL_PATH", str(adapt_root / "models" / "MACE-OFF23_small.model")
        )
        m = torch.load(model_path, map_location="cpu", weights_only=False)
        sd = m.state_dict()
        pref = "products.0.symmetric_contractions."
        mapped = {k: sd[pref + k].float() for k in sc.state_dict() if (pref + k) in sd}
        sc.load_state_dict(mapped, strict=False)
    return sc, sc.contractions[0]


def build_sc_bwd_pack(contraction) -> dict:
    """Extract the contraction coefficients and activation matrices once."""
    return {
        "u3p": contraction.U_tensors(3)
        .detach()
        .float()
        .permute(2, 3, 0, 1)
        .reshape(D * K1, D * D)
        .contiguous(),
        "u2p": contraction.U_tensors(2)
        .detach()
        .float()
        .permute(2, 0, 1)
        .reshape(K2, D * D)
        .contiguous(),
        "u1": contraction.U_tensors(1).detach().float()[:, 0].contiguous(),
        "w3_flat": contraction.weights_max.detach()
        .float()
        .reshape(10, -1)
        .contiguous(),
        "w2_flat": contraction.weights[0].detach().float().reshape(10, -1).contiguous(),
        "w1_flat": contraction.weights[1].detach().float().reshape(10, -1).contiguous(),
    }


def build_real_pack() -> dict:
    _, contraction = _build_module("cpu", real_weights=True)
    return build_sc_bwd_pack(contraction)


class SelfTestInputs(NamedTuple):
    go: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    z1: torch.Tensor
    z2: torch.Tensor
    z3: torch.Tensor


def _self_test_inputs(n, pack) -> SelfTestInputs:
    x = torch.randn(n, 96, D)
    y = torch.zeros(n, 10)
    y[torch.arange(n), torch.randint(0, 10, (n,))] = 1.0
    y = y + 0.05 * torch.randn(n, 10)
    z1 = (y @ pack["w3_flat"]).view(n, K1, 96)
    z2 = (y @ pack["w2_flat"]).view(n, K2, 96)
    z3 = y @ pack["w1_flat"]
    go = torch.randn(n, 96)
    return SelfTestInputs(go, x, y, z1, z2, z3)


def _evaluate_self_test(n, real_weights, seed, contraction, pack, inputs):
    go, x, y, z1, z2, z3 = inputs
    tables = build_sc_bwd_tables(pack)
    gx = golden_sc_bwd_gradx(
        go, x, z1, z2, z3, pack["u3p"], pack["u2p"], pack["u1"], tables
    )
    ref = golden_autograd_gradx(go, x, y, contraction)
    error = (gx - ref).abs().max().item()
    scale = ref.abs().max().item()
    g64 = golden_sc_bwd_gradx(
        go,
        x,
        z1,
        z2,
        z3,
        pack["u3p"],
        pack["u2p"],
        pack["u1"],
        tables,
        dtype=torch.float64,
    )
    error64 = (g64.double() - ref.double()).abs().max().item()
    LOGGER.info(
        "[sc_bwd golden self-test] N=%d real_weights=%s seed=%d", n, real_weights, seed
    )
    LOGGER.info(
        "  grad_x vs autograd : max|Δ|=%.3e scale=%.3e rel=%.2e",
        error,
        scale,
        error / max(scale, 1e-9),
    )
    LOGGER.info(
        "  grad_x vs fp64     : max|Δ|=%.3e rel=%.2e",
        error64,
        error64 / max(scale, 1e-9),
    )
    ok = error / max(scale, 1e-9) < 1e-5 and error64 / max(scale, 1e-9) < 1e-4
    LOGGER.info("  => %s（L1 口径 rel ≤1e-5）", "PASS" if ok else "FAIL")
    return ok


def self_test(n: int = 512, real_weights: bool = True, seed: int = 0) -> bool:
    torch.manual_seed(seed)
    _, contraction = _build_module(torch.device("cpu"), real_weights)
    pack = build_sc_bwd_pack(contraction)
    inputs = _self_test_inputs(n, pack)
    return _evaluate_self_test(n, real_weights, seed, contraction, pack, inputs)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="mace_sc_bwd golden 自检")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--random-weights", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    ok = self_test(n=args.n, real_weights=not args.random_weights, seed=args.seed)
    raise SystemExit(0 if ok else 1)
