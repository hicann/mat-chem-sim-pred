#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""test_torch.py — mace_sc_sparse_cg（CG 稀疏直算前向）op-vs-golden fuzz

用法（adaptation 自己的 venv，卡纪律 ASCEND_RT_VISIBLE_DEVICES=1）：
    python scripts/test_torch.py
    python scripts/test_torch.py --mode sweep
    python scripts/test_torch.py --mode perf

验收口径（PLAN P1-3/P1-4/P1-5 / DESIGN §1/§7；任务门 max rel ≤1e-5 硬上限）：
  * 主门：out op-vs-f32-golden（tests/golden_torch.py golden_sparse_cg，与 kernel
    同链结构——j 主序表逐项累加 + A_t 行流式 + out2 稀疏累加 + 尾段——差异只
    反映 kernel 实现误差）rel = max|Δ| / max|ref| ≤ 1e-5（golden 链内 2.5e-07
    余量 40×；探针先例 1.16e-07），辅报 MERE / MARE
  * 交叉口径：小档 op-vs-fp64-golden（CPU oracle）+ 稀疏 vs 独立稠密纯 torch golden
  * 确定性：同输入 2 连跑逐位一致 + 50 次连续调用输出稳定（零 atomic 结构性成立）
  * 覆盖（DESIGN §7 / WALKTHROUGH §3）：
    - 真实权重（MACE-OFF23_small products.0，CG 结构 u3p 353 nnz）+ 真实激活构造
      （z* = y@W，golden self_test 同配方）
    - 随机稀疏表（同密度档 + 边界空 u2p）——表 builder 唯一用 golden 的
      build_sparse_cg_tables（WALKTHROUGH 纪律：禁自造 builder）
    - shape 矩阵：N=1（单节点退化）、2、8、96、333、512、513、1024、2048、4096、
      4097（VT 非整除/尾 chunk）、49972（满池真实档 M=4,797,312）
    - 非连续输入（x/xt/xtm/z1 转置/切片视图——host .contiguous() 守卫）
    - 表守卫拒绝路径（P > 1024 fail-loud）
    - 调用计数 ≥ 50；满池 50 连调 + 异参交替连调（P1-5 507035 纪律）
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn constants.pt
os.environ.pop("LOCAL_RANK", None)

import torch

try:
    import torch_npu  # noqa: F401  (必须 import 以注册 PrivateUse1)
except ImportError as exc:
    raise RuntimeError("torch_npu not importable") from exc

_HERE = os.path.dirname(os.path.abspath(__file__))
_OP_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_TESTS = os.path.abspath(os.path.join(_OP_ROOT, "tests"))
for _p in (_HERE, _TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from golden_torch import (  # noqa: E402
    _load_symmetric_golden,
    build_sparse_cg_tables,
    golden_sparse_cg,
    sparsity_report,
)

LIB_PATH = os.path.join(_OP_ROOT, "build", "libmace_sc_sparse_cg_ops.so")
torch.ops.load_library(LIB_PATH)
SCG_OP = torch.ops.npu.mace_sc_sparse_cg
assert hasattr(torch.ops.npu, "mace_sc_sparse_cg"), "op not registered"
DEV = torch.device("npu")
LOGGER = logging.getLogger(__name__)

_SYMMETRIC_GOLDEN_CACHE = None


def shared_golden():
    """共享 SymmetricContraction 纯 torch golden 模块（exec 一次缓存）。"""
    global _SYMMETRIC_GOLDEN_CACHE
    if _SYMMETRIC_GOLDEN_CACHE is None:
        _SYMMETRIC_GOLDEN_CACHE = _load_symmetric_golden()
    return _SYMMETRIC_GOLDEN_CACHE


D, K1, K2, C = 16, 23, 4, 96
G_REL_GATE = 1e-5  # L1 主门（任务书口径：max rel ≤ 1e-5 硬上限）
TOTAL_CALLS = 0

TABLE_KEYS = ("tabf_j", "tabf_v", "tabf_w", "tabf_val")


@dataclass(frozen=True)
class CaseSpec:
    tag: str
    x: torch.Tensor
    z1: torch.Tensor
    z2: torch.Tensor
    z3: torch.Tensor
    u1: torch.Tensor
    u3p: torch.Tensor
    u2p: torch.Tensor
    tables: dict
    fp64: bool = False
    dense_ref: bool = True


@dataclass
class RunSummary:
    ok: bool = True
    max_rel: float = 0.0
    cases: int = 0


def record_case(summary, ok, rel=None):
    summary.ok = summary.ok and ok
    if rel is not None:
        summary.max_rel = max(summary.max_rel, rel)
    summary.cases += 1


# ---------------------------------------------------------------------------
# 输入构造（真实权重 pack + 真实激活；golden self_test 同配方）
# ---------------------------------------------------------------------------


def build_real_pack():
    shared = _load_symmetric_golden()
    _, contraction = shared.build_module(torch.device("cpu"), real_weights=True)
    pack = shared.preprocess_weights(contraction)
    return shared, pack


def make_inputs(n, seed, shared, pack, scale=1.0):
    """x/z* 随机激活；z* = y@W（真实权重 W）——量级同 golden self_test。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, C, D, generator=g).mul(scale)
    y = torch.zeros(n, 10)
    y[torch.arange(n), torch.randint(0, 10, (n,), generator=g)] = 1.0
    y = y + 0.05 * torch.randn(n, 10, generator=g)
    z1, z2, z3 = shared.compute_z(None, y, pack)
    return x, z1, z2, z3


def _random_u2_diagonal(generator):
    u2p = torch.zeros(K2, D * D)
    for k2 in range(K2):
        for wd in range(D):
            if torch.rand(1, generator=generator).item() < 0.3:
                u2p[k2, wd * D + wd] = torch.randn(1, generator=generator).item() * 0.25
    return u2p


def make_random_u(seed, density=0.004, empty_u2p=False):
    """随机稀疏权重（同密度档）：u3p [368,256] 随机掩码 + u2p 对角（或空）。"""
    g = torch.Generator().manual_seed(seed)
    u3p = torch.randn(D * K1, D * D, generator=g) * 0.25
    mask = torch.rand(D * K1, D * D, generator=g) < density
    u3p = u3p * mask
    u2p = torch.zeros(K2, D * D) if empty_u2p else _random_u2_diagonal(g)
    u1 = torch.randn(D, generator=g) * 0.5
    u1 = u1 * (torch.rand(D, generator=g) < 0.3)  # 模拟 u1 稀疏（真实仅 1 非零）
    return u3p, u2p, u1


def op_views(x, z1, z2, z3, u1):
    """集成层契约视图：xt = x.transpose(1,2)；xtm = x.permute(2,0,1)（[16, M]）。"""
    n = x.shape[0]
    xt = x.transpose(1, 2).contiguous()
    xtm = x.permute(2, 0, 1).contiguous().view(D, n * C)
    return tuple(t.to(DEV) for t in (x, xt, xtm, z1, z2, z3, u1))


def op_tabs(tables):
    return [tables[k].to(DEV) for k in TABLE_KEYS]


def run_op(x, xt, xtm, z1, z2, z3, u1, tabs):
    global TOTAL_CALLS
    TOTAL_CALLS += 1
    return SCG_OP(x, xt, xtm, z1, z2, z3, u1, *tabs)  # [N, C]


def rel_stats(out_v, ref_v):
    d = (out_v - ref_v).abs()
    max_abs = d.max().item()
    scale = ref_v.abs().max().item()
    rel = max_abs / max(scale, 1e-9)
    denom = ref_v.abs().clamp_min(1e-6)
    elem_rel = d / denom
    mere = elem_rel.mean().item()
    mare = elem_rel.max().item()
    return max_abs, scale, rel, mere, mare


def _check_dense_reference(case, out_v):
    dense = shared_golden().golden_mace_symmetric_contraction(
        case.x, case.z1, case.z2, case.z3, case.u3p, case.u2p, case.u1
    )
    d_dense = (out_v - dense).abs().max().item()
    rel_dense = d_dense / max(dense.abs().max().item(), 1e-9)
    ok = rel_dense < 1e-5
    LOGGER.info(
        "    vs independent-dense golden: max|d|=%.3e rel=%.2e => %s",
        d_dense,
        rel_dense,
        "PASS" if ok else "FAIL",
    )
    return ok


def _check_fp64_reference(case, out_v):
    ref64 = golden_sparse_cg(
        case.x,
        case.z1,
        case.z2,
        case.z3,
        case.u1,
        case.u3p,
        case.u2p,
        case.tables,
        dtype=torch.float64,
    )
    d64 = (out_v.double() - ref64).abs().max().item()
    rel64 = d64 / max(ref64.abs().max().item(), 1e-9)
    ok = rel64 < 1e-4
    LOGGER.info(
        "    fp64 oracle: max|d|=%.3e rel=%.2e => %s",
        d64,
        rel64,
        "PASS" if ok else "FAIL",
    )
    return ok


def check_case(case):
    xc, xtc, xtmc, z1c, z2c, z3c, u1c = op_views(
        case.x, case.z1, case.z2, case.z3, case.u1
    )
    tabs = op_tabs(case.tables)
    out = run_op(xc, xtc, xtmc, z1c, z2c, z3c, u1c, tabs)
    ref = golden_sparse_cg(
        case.x,
        case.z1,
        case.z2,
        case.z3,
        case.u1,
        case.u3p,
        case.u2p,
        case.tables,
    )
    torch.npu.synchronize()
    out_v = out.cpu()
    max_abs, scale, rel, mere, mare = rel_stats(out_v, ref)
    ok = rel < G_REL_GATE
    LOGGER.info(
        "  %s: max|d|=%.3e scale=%.3e rel=%.2e MERE=%.2e MARE=%.2e => %s",
        case.tag,
        max_abs,
        scale,
        rel,
        mere,
        mare,
        "PASS" if ok else "FAIL",
    )
    if case.dense_ref and case.x.shape[0] <= 2048:
        ok = ok and _check_dense_reference(case, out_v)
    if case.fp64 and case.x.shape[0] <= 1024:
        ok = ok and _check_fp64_reference(case, out_v)
    return ok, rel


def run_real_weight_cases(summary, shared, pack, tables):
    u3p, u2p, u1 = pack["u3p"], pack["u2p"], pack["u1"]
    for n in [1, 2, 8, 96, 333, 512, 513, 1024, 2048, 4096, 4097]:
        x, z1, z2, z3 = make_inputs(n, 1000 + n, shared, pack)
        case = CaseSpec(
            f"N={n:5d}",
            x,
            z1,
            z2,
            z3,
            u1,
            u3p,
            u2p,
            tables,
            fp64=n in (1, 96, 512),
        )
        ok, rel = check_case(case)
        record_case(summary, ok, rel)


def _run_noncontiguous_case(n, shared, pack, tables):
    u3p, u2p, u1 = pack["u3p"], pack["u2p"], pack["u1"]
    x, z1, z2, z3 = make_inputs(n, 2000 + n, shared, pack)
    xt = x.transpose(1, 2).contiguous()
    xtm = x.permute(2, 0, 1).contiguous().view(D, n * C)
    x_d, xt_d, xtm_d = x.to(DEV), xt.to(DEV), xtm.to(DEV)
    z1_d, z2_d, z3_d, u1_d = (t.to(DEV) for t in (z1, z2, z3, u1))
    xb = torch.zeros(n, C, D + 4, device=DEV)
    xb[:, :, :D] = x_d
    xnc = xb[:, :, :D]
    xtb = torch.zeros(n, D, C + 4, device=DEV)
    xtb[:, :, :C] = xt_d
    xtnc = xtb[:, :, :C]
    xtmb = torch.zeros(D + 4, n * C, device=DEV)
    xtmb[:D, :] = xtm_d
    xtmnc = xtmb[:D, :]
    z1b = torch.zeros(n, K1 + 3, C, device=DEV)
    z1b[:, :K1, :] = z1_d
    z1nc = z1b[:, :K1, :]
    z3b = torch.zeros(n, C + 8, device=DEV)
    z3b[:, :C] = z3_d
    z3nc = z3b[:, :C]
    out = run_op(xnc, xtnc, xtmnc, z1nc, z2_d, z3nc, u1_d, op_tabs(tables))
    torch.npu.synchronize()
    ref = golden_sparse_cg(x, z1, z2, z3, u1, u3p, u2p, tables)
    _, _, rel, mere, mare = rel_stats(out.cpu(), ref)
    ok = rel < G_REL_GATE
    LOGGER.info(
        "  N=%5d noncontig: rel=%.2e MERE=%.2e MARE=%.2e => %s",
        n,
        rel,
        mere,
        mare,
        "PASS" if ok else "FAIL",
    )
    return ok, rel


def run_noncontiguous_cases(summary, shared, pack, tables):
    LOGGER.info(
        "== 非连续输入（转置/切片视图——host .contiguous() 守卫；视图直接在 device 上"
        "构造，不经 op_views 的 contiguous 物化） =="
    )
    for n in [512, 1024]:
        ok, rel = _run_noncontiguous_case(n, shared, pack, tables)
        record_case(summary, ok, rel)


def _make_random_activations(seed, n=512):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, C, D, generator=g)
    z1 = torch.randn(n, K1, C, generator=g).mul(0.5)
    z2 = torch.randn(n, K2, C, generator=g).mul(0.5)
    z3 = torch.randn(n, C, generator=g).mul(0.5)
    return x, z1, z2, z3


def run_random_sparse_cases(summary):
    LOGGER.info("== 随机稀疏表（同密度档 + 边界：空 u2p） ==")
    for seed, empty2 in [(7, False), (8, True), (9, False)]:
        u3p, u2p, u1 = make_random_u(seed, empty_u2p=empty2)
        tables = build_sparse_cg_tables(u3p, u2p)
        x, z1, z2, z3 = _make_random_activations(seed)
        tag = f"seed={seed} P={tables['P']} P2={tables['P2']}"
        case = CaseSpec(f"N=  512 {tag}", x, z1, z2, z3, u1, u3p, u2p, tables)
        ok, rel = check_case(case)
        record_case(summary, ok, rel)


def check_table_rejection(shared, pack):
    LOGGER.info("== 表守卫拒绝路径（P > 1024 fail-loud） ==")
    u1 = pack["u1"]
    big_u3p = torch.randn(D * K1, D * D) * (torch.rand(D * K1, D * D) < 0.06)
    big_tables = build_sparse_cg_tables(big_u3p, torch.zeros(K2, D * D))
    rejected = False
    try:
        x, z1, z2, z3 = make_inputs(8, 5, shared, pack)
        views = op_views(x, z1, z2, z3, u1)
        SCG_OP(*views, *op_tabs(big_tables))
        torch.npu.synchronize()
    except RuntimeError as runtime_error:
        rejected = "too large" in str(runtime_error)
        LOGGER.info(
            "  P=%s rejected: %s (%s)",
            big_tables["P"],
            "PASS" if rejected else "FAIL",
            str(runtime_error)[:80],
        )
    return rejected


def check_determinism(shared, pack, tables):
    LOGGER.info("== 确定性（同输入 2 连跑逐位一致 + 50 次连续调用稳定） ==")
    u1 = pack["u1"]
    x, z1, z2, z3 = make_inputs(2048, 31337, shared, pack)
    xc, xtc, xtmc, z1c, z2c, z3c, u1c = op_views(x, z1, z2, z3, u1)
    tabs = op_tabs(tables)
    o1 = run_op(xc, xtc, xtmc, z1c, z2c, z3c, u1c, tabs)
    o2 = run_op(xc, xtc, xtmc, z1c, z2c, z3c, u1c, tabs)
    torch.npu.synchronize()
    det_ok = torch.equal(o1, o2)
    LOGGER.info("  同输入两次逐位一致: %s", "PASS" if det_ok else "FAIL")
    first = o1.clone()
    for _ in range(50):
        out = run_op(xc, xtc, xtmc, z1c, z2c, z3c, u1c, tabs)
    torch.npu.synchronize()
    stable = torch.equal(out, first)
    LOGGER.info("  50 次连续调用输出稳定: %s", "PASS" if stable else "FAIL")
    return det_ok and stable


def _check_full_pool_accuracy(shared, pack, tables, tabs):
    u1, u3p, u2p = pack["u1"], pack["u3p"], pack["u2p"]
    x, z1, z2, z3 = make_inputs(49972, 424242, shared, pack)
    views = op_views(x, z1, z2, z3, u1)
    out = run_op(*views, tabs)
    torch.npu.synchronize()
    ref = golden_sparse_cg(x, z1, z2, z3, u1, u3p, u2p, tables)
    _, _, rel, mere, mare = rel_stats(out.cpu(), ref)
    ok = rel < G_REL_GATE
    LOGGER.info(
        "  N=49972: rel=%.2e MERE=%.2e MARE=%.2e => %s",
        rel,
        mere,
        mare,
        "PASS" if ok else "FAIL",
    )
    return ok, rel, views


def _check_full_pool_reuse(shared, pack, views, tabs):
    x, z1, z2, z3 = make_inputs(4096, 777, shared, pack)
    small_views = op_views(x, z1, z2, z3, pack["u1"])
    crash = False
    try:
        for _ in range(8):
            run_op(*small_views, tabs)
            run_op(*views, tabs)
        for _ in range(50):
            run_op(*views, tabs)
        torch.npu.synchronize()
    except RuntimeError as runtime_error:
        crash = True
        LOGGER.info("  满池连调异常: %s", str(runtime_error)[:120])
    LOGGER.info(
        "  异参交替 16 + 同参 50 连调零 507035: %s", "PASS" if not crash else "FAIL"
    )
    return not crash


def run_full_pool_case(summary, shared, pack, tables):
    LOGGER.info("== 满池真实档 N=49972（M=4,797,312）+ P1-5 50 连调 507035 纪律 ==")
    tabs = op_tabs(tables)
    ok, rel, views = _check_full_pool_accuracy(shared, pack, tables, tabs)
    reuse_ok = _check_full_pool_reuse(shared, pack, views, tabs)
    record_case(summary, ok and reuse_ok, rel)


def main() -> int:
    summary = RunSummary()
    LOGGER.info("== 真实权重表（CG 结构 353 nnz）+ 真实激活构造 ==")
    shared, pack = build_real_pack()
    u3p, u2p, u1 = pack["u3p"], pack["u2p"], pack["u1"]
    LOGGER.info("   sparsity: %s", sparsity_report(u3p, u2p, u1))
    tables = build_sparse_cg_tables(u3p, u2p)
    LOGGER.info(
        "   P=%s (pad %s), P2=%s", tables["P"], tables["tabf_j"].numel(), tables["P2"]
    )
    run_real_weight_cases(summary, shared, pack, tables)
    run_noncontiguous_cases(summary, shared, pack, tables)
    run_random_sparse_cases(summary)
    record_case(summary, check_table_rejection(shared, pack))
    summary.ok = summary.ok and check_determinism(shared, pack, tables)
    run_full_pool_case(summary, shared, pack, tables)
    passed = summary.ok and TOTAL_CALLS >= 50
    LOGGER.info(
        "\n== 汇总: cases=%s calls=%s max_rel=%.2e => %s",
        summary.cases,
        TOTAL_CALLS,
        summary.max_rel,
        "ALL PASS" if passed else "FAIL",
    )
    return 0 if passed else 1


def perf_mode() -> int:
    """L4 取证口径：warmup 3 + 20 iters + 末尾单次 sync（隔离计时纪律）。"""
    shared, pack = build_real_pack()
    tables = build_sparse_cg_tables(pack["u3p"], pack["u2p"])
    tabs = op_tabs(tables)
    x, z1, z2, z3 = make_inputs(49972, 999, shared, pack)
    views = op_views(x, z1, z2, z3, pack["u1"])
    vt = os.environ.get("CANNBOT_SCG_VT", "768")
    for _ in range(3):
        run_op(*views, tabs)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        run_op(*views, tabs)
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1e3
    LOGGER.info(
        "[perf] N=49972 VT=%s: %.2f ms/call（op 全链 gen_a+sparse_mm+tail2；输入常驻，不含 H2D/D2H）",
        vt,
        dt,
    )
    return 0


def sweep_mode() -> int:
    """
    P2 VT 扫描，每档带 op-vs-golden 正确性陪跑（WALKTHROUGH F2 纪律）。
    VT=1024 恰踩 4096B repeat 边界，必须先过 L1 正确性再计吞吐。
    """
    shared, pack = build_real_pack()
    u3p, u2p, u1 = pack["u3p"], pack["u2p"], pack["u1"]
    tables = build_sparse_cg_tables(u3p, u2p)
    tabs = op_tabs(tables)
    x, z1, z2, z3 = make_inputs(4096, 777, shared, pack)
    ref = golden_sparse_cg(x, z1, z2, z3, u1, u3p, u2p, tables)
    views = op_views(x, z1, z2, z3, u1)
    large = make_inputs(49972, 999, shared, pack)
    large_views = op_views(*large, u1)
    for vt in (512, 768, 1024):
        os.environ["CANNBOT_SCG_VT"] = str(vt)
        out = run_op(*views, tabs)
        torch.npu.synchronize()
        _, _, rel, _, _ = rel_stats(out.cpu(), ref)
        LOGGER.info(
            "[sweep] VT=%4d: rel=%.2e %s", vt, rel, "OK" if rel < G_REL_GATE else "BAD"
        )
        for _ in range(3):
            run_op(*large_views, tabs)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            run_op(*large_views, tabs)
        torch.npu.synchronize()
        dt = (time.perf_counter() - t0) / 10 * 1e3
        LOGGER.info("[sweep-perf] VT=%4d: %.2f ms/call", vt, dt)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="mace_sc_sparse_cg op-vs-golden fuzz")
    ap.add_argument("--mode", default="main", choices=["main", "sweep", "perf"])
    args = ap.parse_args()
    if args.mode == "sweep":
        raise SystemExit(sweep_mode())
    if args.mode == "perf":
        raise SystemExit(perf_mode())
    raise SystemExit(main())
