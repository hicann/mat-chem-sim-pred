# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
golden_symmetric_contraction.py — SymmetricContraction 的纯 torch 数学参考（精度对照基准）

语义 = mace.modules.symmetric_contraction.Contraction.forward（correlation=3，
cubic+quadratic+linear 三段收缩），已对真实 checkpoint 权重数值验证
（TRIAGE.md §0：forward rel 2.4e-7，grad_x 1.53e-5，fp32 重排序噪声量级）。

golden 刻意采用与 Ascend C 算子相同的计算结构（A-ext 拼接 GEMM + 尾段），
使 sparse-op-vs-golden 的差异只反映 kernel 实现误差，而不是公式差异：

  z1[n,k,c] = Σ_e y[n,e]·W3[e,k,c]      （mm：z1 = y @ W3.view(E,-1) → [N,K1,C]，
                                          自然 mm 输出布局，全管线零 transpose）
  A_ext[n,c, 0..K1*D)   = x[n,c,i]·z1[n,k,c]   j = i*K1+k（i-major）
  A_ext[n,c, K1*D..+K2) = z2[n,k,c]             （quadratic 块）
  c2[n,c,(w,v)] = A_ext[n,c,:] @ B_ext          B_ext = [u3p; u2p] [K1*D+K2, D*D]
  out2[n,c,w]   = Σ_v c2[n,c,w,v]·x[n,c,v]
  out[n,c]      = Σ_v (out2[n,c,v] + u1[v]·z3[n,c])·x[n,c,v]

只依赖标准 torch 算子（CPU / CUDA / NPU 通用），供 SCG/SC_BWD 测试与
Reviewer 的 op-vs-golden fuzz 使用；不加载任何自定义算子共享库。
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

# e3nn.o3 内部 torch.load(constants.pt) 在 torch 2.12 默认 weights_only 下抛
# UnpicklingError；与历史 NPU 测试脚本同款处理（须在 import torch 前设置）
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import torch

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 权重打包：mace Contraction 模块 → 算子输入格式（host 侧一次性预处理）
# ---------------------------------------------------------------------------


def preprocess_weights(contraction) -> Dict[str, torch.Tensor]:
    """mace Contraction → 算子常量包（f32，无梯度）。

    Args:
        contraction: mace.modules.symmetric_contraction.Contraction 实例
                     （要求 correlation == 3，MACE-OFF23 全系满足）

    Returns:
        dict:
          w3_flat  [E, K1*C]   z1 = y @ w3_flat → [N, K1, C]
          w2_flat  [E, K2*C]   z2 = y @ w2_flat → [N, K2, C]
          w1_flat  [E, C]      z3 = y @ w1_flat → [N, C]
          u3p      [D*K1, D*D] rows j=i*K1+k, cols w*D+v ← U3[w,v,i,k]
          u2p      [K2, D*D]   rows k, cols w*D+v       ← U2[w,v,k]
          u1       [D]                                  ← U1[:, 0]
    """
    if contraction.correlation != 3:
        raise ValueError(f"correlation must be 3, got {contraction.correlation}")
    u3 = contraction.U_tensors(3).detach().float()
    u2 = contraction.U_tensors(2).detach().float()
    u1_tensor = contraction.U_tensors(1).detach().float()
    weights3 = contraction.weights_max.detach().float()
    weights2 = contraction.weights[0].detach().float()
    weights1 = contraction.weights[1].detach().float()

    num_elements, k1, channels = weights3.shape
    k2 = weights2.shape[1]
    dim = u3.shape[0]

    u3p = u3.permute(2, 3, 0, 1).reshape(dim * k1, dim * dim).contiguous()  # (i,k,w,v)
    u2p = u2.permute(2, 0, 1).reshape(k2, dim * dim).contiguous()  # (k,w,v)
    u1 = u1_tensor[:, 0].contiguous()
    return {
        "w3_flat": weights3.reshape(num_elements, k1 * channels).contiguous(),
        "w2_flat": weights2.reshape(num_elements, k2 * channels).contiguous(),
        "w1_flat": weights1.reshape(num_elements, channels).contiguous(),
        "u3p": u3p,
        "u2p": u2p,
        "u1": u1,
        "meta": {"E": num_elements, "K1": k1, "K2": k2, "C": channels, "D": dim},
    }


# ---------------------------------------------------------------------------
# golden：算子级（与 kernel 同结构）
# ---------------------------------------------------------------------------


def compute_z(
    x_f32_not_used, y: torch.Tensor, pack: Dict[str, torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """z1/z2/z3 预计算（与集成层一致：3 个 torch mm，自然布局零转置）。"""
    z1 = (y @ pack["w3_flat"]).view(y.shape[0], -1, pack["meta"]["C"])  # [N,K1,C]
    z2 = (y @ pack["w2_flat"]).view(y.shape[0], -1, pack["meta"]["C"])  # [N,K2,C]
    z3 = y @ pack["w1_flat"]  # [N,C]
    return z1, z2, z3


def _validate_golden_shapes(x, z1, z2, u3p, u2p, u1):
    if x.dim() != 3:
        raise ValueError(f"x must be [N,C,D], got {tuple(x.shape)}")
    n, channels, dim = x.shape
    k1 = z1.shape[1]
    k2 = z2.shape[1]
    if u3p.shape != (dim * k1, dim * dim):
        raise ValueError(
            f"u3p must be [{dim * k1},{dim * dim}], got {tuple(u3p.shape)}"
        )
    if u2p.shape != (k2, dim * dim):
        raise ValueError(f"u2p must be [{k2},{dim * dim}], got {tuple(u2p.shape)}")
    if u1.shape != (dim,):
        raise ValueError(f"u1 must be [{dim}], got {tuple(u1.shape)}")
    return n, channels, dim, k1, k2


def golden_mace_symmetric_contraction(
    x: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    u3p: torch.Tensor,
    u2p: torch.Tensor,
    u1: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """纯 torch golden（算子签名同构，计算结构与 kernel 一致）。

    Args:
        x:   [N, C, D]  f32（D=16）
        z1:  [N, K1, C] f32（K1=23，z1[n,k,c] = Σ_e y·W3）
        z2:  [N, K2, C] f32（K2=4）
        z3:  [N, C]     f32
        u3p: [D*K1, D*D] f32 常量（行 j=i*K1+k，列 w*D+v）
        u2p: [K2, D*D]  f32 常量
        u1:  [D]        f32 常量
        dtype: 内部计算精度（默认输入 dtype；给 torch.float64 可做高精度 oracle）

    Returns:
        out: [N, C]
    """
    n, channels, dim, k1, k2 = _validate_golden_shapes(x, z1, z2, u3p, u2p, u1)

    if dtype is not None:
        x, z1, z2, z3, u3p, u2p, u1 = (
            t.to(dtype) for t in (x, z1, z2, z3, u3p, u2p, u1)
        )

    # A_ext [N, C, D*K1 + K2]：cubic 外积块（j = i*K1+k，i-major）+ quadratic 块
    a_cubic = torch.einsum("nci,nkc->ncik", x, z1).reshape(n, channels, dim * k1)
    a_quad = z2.transpose(1, 2)  # [N, C, K2]
    a_ext = torch.cat([a_cubic, a_quad], dim=2)
    b_ext = torch.cat([u3p, u2p], dim=0)  # [D*K1+K2, D*D]

    c2 = a_ext @ b_ext  # [N, C, D*D] ← 单一 GEMM 折叠 cubic+quadratic（消 add/14.7GB）
    c2v = c2.view(n, channels, dim, dim)

    # 尾段（bmm1+linear+bmm2 融合）
    out2 = (c2v * x.unsqueeze(2)).sum(-1)  # [N,C,D]  Σ_v
    c3 = out2 + u1[None, None, :] * z3[:, :, None]  # 一阶项
    out = (c3 * x).sum(-1)  # [N,C]
    return out


# ---------------------------------------------------------------------------
# golden：模块级（终极真值，直接调 mace 原实现）
# ---------------------------------------------------------------------------


def golden_module_forward(
    x: torch.Tensor,
    y: torch.Tensor,
    contraction,
) -> torch.Tensor:
    """直接调 mace Contraction.forward（原 opt_einsum 路径）作为终极对照。"""
    with torch.no_grad():
        return contraction(x, y)


# ---------------------------------------------------------------------------
# 反传 golden（grad_x；y/权重无梯度）
# ---------------------------------------------------------------------------


def golden_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    u3p: torch.Tensor,
    u2p: torch.Tensor,
    u1: torch.Tensor,
) -> torch.Tensor:
    """grad_x 的纯 torch 参考（autograd 穿 golden forward；可用 fp64 提精度）。"""
    xg = x.detach().clone().requires_grad_(True)
    out = golden_mace_symmetric_contraction(xg, z1, z2, z3, u3p, u2p, u1, dtype=x.dtype)
    out.backward(grad_out.expand_as(out).to(out.dtype))
    return xg.grad


# ---------------------------------------------------------------------------
# 自检：golden vs 真实 mace 模块（随机数据 + 真实/随机权重）
# ---------------------------------------------------------------------------


def build_module(device: torch.device, real_weights: bool):
    import sys

    mace_root = os.environ.get("MACE_ROOT")
    if mace_root and mace_root not in sys.path:
        sys.path.insert(0, mace_root)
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
        model_path = os.environ.get("MACE_MODEL_PATH")
        if not model_path:
            raise RuntimeError("MACE_MODEL_PATH is required when real_weights=True")
        m = torch.load(model_path, map_location="cpu", weights_only=False)
        sd = m.state_dict()
        pref = "products.0.symmetric_contractions."
        mapped = {k: sd[pref + k].float() for k in sc.state_dict() if (pref + k) in sd}
        sc.load_state_dict(mapped, strict=False)
    return sc, sc.contractions[0]


def self_test(n: int = 64, real_weights: bool = True, seed: int = 0) -> bool:
    """golden（算子结构）vs mace 模块 forward + grad_x 对拍。CPU 可跑。"""
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    sc, c = build_module(dev, real_weights)
    pack = preprocess_weights(c)

    x = torch.randn(n, 96, 16, device=dev)
    y = torch.zeros(n, 10, device=dev)
    y[torch.arange(n), torch.randint(0, 10, (n,))] = 1.0
    y = y + 0.05 * torch.randn(n, 10, device=dev)  # 容忍非严格 one-hot

    z1, z2, z3 = compute_z(None, y, pack)
    mine = golden_mace_symmetric_contraction(
        x, z1, z2, z3, pack["u3p"], pack["u2p"], pack["u1"]
    )
    ref = golden_module_forward(x, y, c)
    d_fwd = (mine - ref).abs().max().item()

    # grad_x 对拍（vs 原生 autograd on mace 模块）
    xg = x.clone().requires_grad_(True)
    sc(xg, y).sum().backward()
    gx_ref = xg.grad
    g = torch.ones_like(ref)
    gx = golden_backward(g, x, z1, z2, z3, pack["u3p"], pack["u2p"], pack["u1"])
    d_bwd = (gx - gx_ref).abs().max().item()

    scale = ref.abs().max().item()
    LOGGER.info("[golden self-test] N=%s real_weights=%s", n, real_weights)
    LOGGER.info(
        "  forward : max|Δ|=%.3e  (ref scale %.3e, rel %.2e)",
        d_fwd,
        scale,
        d_fwd / max(scale, 1e-9),
    )
    LOGGER.info("  grad_x  : max|Δ|=%.3e", d_bwd)
    ok = d_fwd / max(scale, 1e-9) < 1e-5 and d_bwd < 1e-3
    LOGGER.info(
        "  => %s (fp32 重排序噪声量级：fwd rel <1e-5, grad <1e-3)",
        "PASS" if ok else "FAIL",
    )
    return ok


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="SymmetricContraction 纯 torch golden 自检")
    p.add_argument("--n", type=int, default=64)
    p.add_argument(
        "--random-weights", action="store_true", help="不加载 checkpoint，用随机权重"
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    ok = self_test(n=args.n, real_weights=not args.random_weights, seed=args.seed)
    raise SystemExit(0 if ok else 1)
