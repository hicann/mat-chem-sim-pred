# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""golden_torch.py — mace_sc_sparse_cg 的纯 torch golden 参考实现（精度对照基准）

语义 = CG 稀疏直算前向（SymmetricContraction correlation=3，forward 全链）。
CPU 可跑（标准 torch 算子），供 scripts/test_torch.py 与 Reviewer 的 op-vs-golden fuzz 使用。

设计要点：
  - 刻意采用与 Ascend C kernel 相同的链结构（j 主序 nnz 表逐项累加 + A_t 行流式 +
    out2 [16, M] 稀疏累加 + 尾段 Σ_w/u1 链），使 op-vs-golden 差异只反映 kernel 实现
    误差，而不是公式差异
  - A_t 行按 j 主序"现算现用"（不物化 [372, M] 全量），与 kernel 的 A_t workspace 行
    流式消费同构 —— fp32 中间量舍入路径一致（A_t 行 = gen_a 的 Mul 输出、
    tmp = A_t⊙xtm 的 Mul 输出、Axpy 累加）
  - 独立真值对照：① 共享稠密纯 torch golden（md/common/
    golden_symmetric_contraction.py，GEMM 折叠链）；② 原生 mace SymmetricContraction forward；
    ③ 同结构 fp64 oracle
  - 表构建 = kernel 契约的 host 侧预处理（merged j 主序表：u3p 353 项 + u2p 16 项
    并入 j = 368+k' 的 A_t 行号，pad8 32B 对齐；P/P2 守卫同 sc_bwd：≤1024 / 密度 ≤2%）

验证记录（2026-12-01，真实 MACE-OFF23_small products.0 权重，CPU，self_test() 输出）：
  N=64/512/2048 × 3 seed（9/9 PASS）：sparse 链 vs 独立稠密纯 torch golden rel ≤ 2.5e-07；
  vs 原生 mace forward rel ≤ 1.5e-07（Phase-1 golden 同口径量级）；
  fp64 oracle |Δ| ≤ 4.6e-13（数学恒等，差异纯 fp32 重排序噪声）。同 seed 两次运行逐位一致。
"""

from __future__ import annotations

import importlib.util
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn constants.pt
os.environ.pop("LOCAL_RANK", None)  # 引擎环境残留 "0,1" 会毒化 torchmetrics import

import torch

LOGGER = logging.getLogger(__name__)

D, K1, K2, C = 16, 23, 4, 96
J = D * K1 + K2  # 372（A_t 有效行；u2p 行号 = 368+k'）
J_U3 = D * K1  # 368

_SYMMETRIC_GOLDEN = (
    Path(__file__).resolve().parents[2] / "common" / "golden_symmetric_contraction.py"
)

# 表守卫（与 sc_bwd / cannbot_ops.build_sc_bwd_tables 同阈值）
TABLE_MAX_NNZ = 1024
TABLE_MAX_DENSITY = 0.02


# ---------------------------------------------------------------------------
# 共享纯数学 golden 复用（稠密对照 + 权重预处理 + z 预计算 + mace 模块构建）
# ---------------------------------------------------------------------------


def _load_symmetric_golden():
    spec = importlib.util.spec_from_file_location(
        "mace_shared_symmetric_golden", _SYMMETRIC_GOLDEN.as_posix()
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# nnz 表（host 侧一次预处理；j 主序 = kernel 的 A_t 行流式消费序 + 确定性归约序）
# ---------------------------------------------------------------------------


def build_sparse_cg_tables(
    u3p: torch.Tensor, u2p: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """u3p [368,256] / u2p [4,256] → 合并 j 主序 nnz 表。

    表项 (j, v, w, val)：
      u3p: j = i*K1 + k ∈ [0,368)、p = w*16+v → 拆解出 w/v
      u2p: j = J_U3 + k' ∈ [368,372)（A_t 的 z2 尾行）
    排序：j 升序、次 w、次 v（稳定）——固定序 = 确定性归约 + kernel 行流式复用。
    pad 到 8 元素倍数（32B 对齐拷贝纪律，sc_bwd 先例）；pad 项 val=0 零贡献。

    返回: tabf_j [P'] int32、tabf_v [P'] int32、tabf_w [P'] int32、tabf_val [P'] f32
          （P' 为 pad 后长度）+ "P" 真长度 + "P2"（u2p 项数，审计用）
    """
    nz = torch.nonzero(u3p).cpu()
    j3 = nz[:, 0]
    w3 = nz[:, 1] // D
    v3 = nz[:, 1] % D
    val3 = u3p.cpu()[nz[:, 0], nz[:, 1]]

    nz2 = torch.nonzero(u2p).cpu()
    j2 = nz2[:, 0] + J_U3
    w2 = nz2[:, 1] // D
    v2 = nz2[:, 1] % D
    val2 = u2p.cpu()[nz2[:, 0], nz2[:, 1]]

    j = torch.cat([j3, j2])
    w = torch.cat([w3, w2])
    v = torch.cat([v3, v2])
    val = torch.cat([val3, val2])
    order = torch.argsort(j * 65536 + w * 256 + v, stable=True)
    j, w, v, val = j[order], w[order], v[order], val[order]

    def pad8(t: torch.Tensor) -> torch.Tensor:
        n = (t.numel() + 7) // 8 * 8
        out = torch.zeros(n, dtype=t.dtype)
        out[: t.numel()] = t
        return out

    return {
        "tabf_j": pad8(j.to(torch.int32)),
        "tabf_v": pad8(v.to(torch.int32)),
        "tabf_w": pad8(w.to(torch.int32)),
        "tabf_val": pad8(val),
        "P": int(j.shape[0]),
        "P2": int(nz2.shape[0]),
    }


def sparsity_report(
    u3p: torch.Tensor, u2p: torch.Tensor, u1: torch.Tensor
) -> Dict[str, int]:
    """稀疏度审计（TRIAGE/DESIGN 证据口径；2026-12-01 实测 small/medium 同构）。

    实测（MACE-OFF23_small 与 medium 的 products.0.symmetric_contractions.contractions.0，
    U_matrix_* 为 CG 常量跨 checkpoint 不变）：
      u3p nnz=353/94208（0.375%）、distinct_j=99、distinct_p=234、23 个 k 平面全部有项；
      u2p nnz=16（全 w==v 对角）；u1 nnz=1；A_t 有效消费行 103/372。
    """
    u3p, u2p, u1 = u3p.cpu(), u2p.cpu(), u1.cpu()
    nz = torch.nonzero(u3p)
    jrows = set(int(t) for t in nz[:, 0])
    pcols = set(int(t) for t in nz[:, 1])
    return {
        "u3p_nnz": int(nz.shape[0]),
        "u3p_numel": int(u3p.numel()),
        "u3p_density_pct": round(float(nz.shape[0]) / u3p.numel() * 100, 4),
        "u3p_distinct_j": len(jrows),
        "u3p_distinct_p": len(pcols),
        "u2p_nnz": int(torch.count_nonzero(u2p)),
        "u1_nnz": int(torch.count_nonzero(u1)),
        "at_rows_consumed": len(jrows) + K2,
        "at_rows_total": J,
    }


# ---------------------------------------------------------------------------
# golden：CG 稀疏直算前向（与 kernel 同结构）
# ---------------------------------------------------------------------------


def _at_row(
    j: int, xt: torch.Tensor, z1m: torch.Tensor, z2m: torch.Tensor
) -> torch.Tensor:
    """A_t 第 j 行 [M]（gen_a 语义，行流式现算）。

    j ∈ [0,368)：A_t[j, m] = xt[n, i, c] ⊙ z1[n, k, c]，j = i*K1+k
    j ∈ [368,372)：A_t[j, m] = z2[n, j-368, c]
    xt [N,D,C]（集成层 x.transpose(1,2)）；z1m [K1, M] / z2m [K2, M]（n,c 平铺）
    """
    if j < J_U3:
        i, k = j // K1, j % K1
        return xt[:, i, :].reshape(-1) * z1m[k]
    return z2m[j - J_U3]


def _accumulate_sparse(tables, xt, z1m, z2m, xtm, dtype, m):
    tj, tv, tw, tval = (
        tables["tabf_j"],
        tables["tabf_v"],
        tables["tabf_w"],
        tables["tabf_val"],
    )
    p = int(tables.get("P", torch.count_nonzero(tval).item()))
    out2 = torch.zeros(D, m, dtype=dtype)
    cur_j = -1
    at = None
    for e in range(p):
        j, v, w, val = int(tj[e]), int(tv[e]), int(tw[e]), float(tval[e])
        if j != cur_j:
            at = _at_row(j, xt, z1m, z2m)
            cur_j = j
        tmp = at * xtm[v]
        out2[w] += val * tmp
    return out2


def _finish_sparse(out2, xtm, xm, z3m, u1, dtype, n):
    s = (out2 * xtm).sum(dim=0)
    u1x = (xm * u1.to(dtype)).sum(dim=1)
    return (s + z3m * u1x).reshape(n, C)


def golden_sparse_cg(
    x: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    u1: torch.Tensor,
    u3p: torch.Tensor,
    u2p: torch.Tensor,
    tables: Optional[Dict[str, torch.Tensor]] = None,
    dtype: Optional[torch.dtype] = None,
    want_out2: bool = False,
):
    """mace_sc_sparse_cg 的纯 torch 参考（算子语义同构，链结构与 kernel 一致）。

    Args:
        x [N,96,16] / z1 [N,23,96] / z2 [N,4,96] / z3 [N,96] / u1 [16]（自然布局）
        u3p [368,256] / u2p [4,256] 常量（缺省表时现建）
        dtype: 内部精度（fp64 可作 oracle）
        want_out2: 额外返回 out2 [16, M]（L1 fuzz 归因用）

    Returns:
        out [N,96]（主返回）；want_out2 时 (out, out2 [16, N*96] (w,m) 行主序)
    """
    if x.dim() != 3 or x.shape[1] != C or x.shape[2] != D:
        raise ValueError(f"x must be [N,96,16], got {tuple(x.shape)}")
    if tables is None:
        tables = build_sparse_cg_tables(u3p, u2p)
    if dtype is not None:
        x, z1, z2, z3, u1 = (t.to(dtype) for t in (x, z1, z2, z3, u1))
    n = x.shape[0]
    m = n * C
    xt = x.transpose(1, 2).contiguous()  # [N,16,96]（gen_a 消费布局）
    z1m = z1.permute(1, 0, 2).reshape(K1, m)  # [23, M]
    z2m = z2.permute(1, 0, 2).reshape(K2, m)  # [4, M]
    xtm = x.permute(2, 0, 1).reshape(D, m)  # [16, M]（稀疏核 v/w 行消费布局）
    xm = x.reshape(m, D)  # [M,16]（尾段 AR-reduce 消费布局）
    z3m = z3.reshape(m)

    out2 = _accumulate_sparse(tables, xt, z1m, z2m, xtm, x.dtype, m)
    out = _finish_sparse(out2, xtm, xm, z3m, u1, x.dtype, n)
    if want_out2:
        return out, out2
    return out


# ---------------------------------------------------------------------------
# self_test：三级对照（独立稠密纯 torch golden / 原生 mace forward / fp64 oracle）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelfTestMetrics:
    scale: float
    sparse_vs_dense: float
    sparse_vs_module: float
    oracle: float
    determinism: float


def _make_self_test_inputs(n, dev, shared, pack):
    x = torch.randn(n, C, D, device=dev)
    y = torch.zeros(n, 10, device=dev)
    y[torch.arange(n), torch.randint(0, 10, (n,))] = 1.0
    y = y + 0.05 * torch.randn(n, 10, device=dev)
    z1, z2, z3 = shared.compute_z(None, y, pack)
    return x, y, z1, z2, z3


def _measure_self_test(shared, contraction, pack, x, y, z_values):
    z1, z2, z3 = z_values
    u3p, u2p, u1 = pack["u3p"], pack["u2p"], pack["u1"]
    mine = golden_sparse_cg(x, z1, z2, z3, u1, u3p, u2p)
    dense = shared.golden_mace_symmetric_contraction(x, z1, z2, z3, u3p, u2p, u1)
    ref = shared.golden_module_forward(x, y, contraction)
    scale = ref.abs().max().item()
    sparse_vs_dense = (mine - dense).abs().max().item()
    sparse_vs_module = (mine - ref).abs().max().item()

    mine64 = golden_sparse_cg(x, z1, z2, z3, u1, u3p, u2p, dtype=torch.float64)
    dense64 = shared.golden_mace_symmetric_contraction(
        x.to(torch.float64),
        z1.to(torch.float64),
        z2.to(torch.float64),
        z3.to(torch.float64),
        u3p.to(torch.float64),
        u2p.to(torch.float64),
        u1.to(torch.float64),
    )
    oracle = (mine64 - dense64).abs().max().item()
    mine2 = golden_sparse_cg(x, z1, z2, z3, u1, u3p, u2p)
    determinism = (mine - mine2).abs().max().item()
    return SelfTestMetrics(
        scale, sparse_vs_dense, sparse_vs_module, oracle, determinism
    )


def _log_self_test(n, seed, metrics):
    LOGGER.info("[sparse-cg] N=%s seed=%s scale=%.4g", n, seed, metrics.scale)
    LOGGER.info(
        "[sparse-cg]   sparse vs independent-dense : max|Δ|=%.3e rel=%.3e",
        metrics.sparse_vs_dense,
        metrics.sparse_vs_dense / metrics.scale,
    )
    LOGGER.info(
        "[sparse-cg]   sparse vs mace forward      : max|Δ|=%.3e rel=%.3e",
        metrics.sparse_vs_module,
        metrics.sparse_vs_module / metrics.scale,
    )
    LOGGER.info("[sparse-cg]   fp64 oracle  |Δ|            : %.3e", metrics.oracle)
    LOGGER.info("[sparse-cg]   determinism  |Δ|            : %.3e", metrics.determinism)


def self_test(n: int = 512, real_weights: bool = True, seed: int = 0) -> bool:
    """Check the sparse reference against independent dense, module and fp64 paths."""
    shared = _load_symmetric_golden()
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    _, contraction = shared.build_module(dev, real_weights)
    pack = shared.preprocess_weights(contraction)
    u3p, u2p, u1 = pack["u3p"], pack["u2p"], pack["u1"]
    LOGGER.info("[sparse-cg] sparsity: %s", sparsity_report(u3p, u2p, u1))
    x, y, z1, z2, z3 = _make_self_test_inputs(n, dev, shared, pack)
    metrics = _measure_self_test(shared, contraction, pack, x, y, (z1, z2, z3))
    _log_self_test(n, seed, metrics)
    ok = (
        metrics.sparse_vs_dense / metrics.scale < 1e-5
        and metrics.sparse_vs_module / metrics.scale < 1e-5
        and metrics.determinism == 0.0
        and metrics.oracle < 1e-10
    )
    LOGGER.info("[sparse-cg] self_test %s", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = []
    for n in (64, 512, 2048):
        for seed in (0, 1, 2):
            results.append(self_test(n=n, real_weights=True, seed=seed))
    LOGGER.info(
        "\n[sparse-cg] ALL %s (%s/%s)",
        "PASS" if all(results) else "FAIL",
        sum(results),
        len(results),
    )
