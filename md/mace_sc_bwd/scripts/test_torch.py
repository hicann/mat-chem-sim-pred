#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""test_torch.py — mace_sc_bwd（SymmetricContraction 融合反传）op-vs-golden fuzz

用法（adaptation 自己的 venv，卡纪律 ASCEND_RT_VISIBLE_DEVICES=1）：
    python scripts/test_torch.py
    python scripts/test_torch.py --perf
    python scripts/test_torch.py --sweep

验收口径（PLAN P4-L1 / DESIGN §1/§8；任务门 max rel ≤1e-5 硬上限）：
  * 主门：gxt op-vs-f32-golden（tests/golden_torch.py golden_sc_bwd_components，
    与 kernel 同链结构——差异只反映 kernel 实现误差）
    rel = max|Δ| / max|ref| ≤ 1e-5（fp32 求和重排序噪声 ~1e-6 量级预期；
    探针先例 1.16e-07），辅报 MERE / MARE
  * 交叉口径：小档 op-vs-fp64-golden（CPU oracle，DESIGN §8 双精度 oracle）
  * 确定性：同输入 2 连跑逐位一致 + 50 次连续调用输出稳定（零 atomic 结构性成立）
  * 覆盖（DESIGN §8 / WALKTHROUGH §3）：
    - 真实权重（MACE-OFF23_small products.0，CG 结构 u3p 353 nnz）+ 真实激活构造
      （z* = y@W，golden self_test 同配方）
    - 随机稀疏表（同密度档 + 边界 P2=0 + 单 k 组）——表 builder 唯一用 golden
      的 build_sc_bwd_tables（WALKTHROUGH F3：禁抄探针 (j,p) 字典序 builder）
    - shape 矩阵：N=1（空段/短段——F1 修复回归网）、2、8、96、333、512、513、
      1024、4096、4097（Mc 非整除）、49972（满池真实档 M=4,797,312）
    - 非连续输入（x/z1/z2/z3/go 转置/切片视图——host .contiguous() 守卫）
    - 调用计数 ≥ 50
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn constants.pt

import torch

LOGGER = logging.getLogger(__name__)

try:
    import torch_npu  # noqa: F401  (必须 import 以注册 PrivateUse1)
except ImportError as exc:
    raise ImportError("torch_npu not importable") from exc

_HERE = os.path.dirname(os.path.abspath(__file__))
_OP_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_TESTS = os.path.abspath(os.path.join(_OP_ROOT, "tests"))
for _p in (_HERE, _TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from golden_torch import (  # noqa: E402
    build_real_pack,
    build_sc_bwd_tables,
    golden_sc_bwd_components,
)

LIB_PATH = os.path.join(_OP_ROOT, "build", "libmace_sc_bwd_ops.so")
torch.ops.load_library(LIB_PATH)
BWD_OP = torch.ops.npu.mace_sc_bwd
assert hasattr(torch.ops.npu, "mace_sc_bwd"), "op not registered"
DEV = torch.device("npu")

D, K1, K2, C = 16, 23, 4, 96
G_REL_GATE = 1e-5  # L1 主门（任务书口径：max rel ≤ 1e-5 硬上限）
TOTAL_CALLS = 0

TABLE_KEYS = ("tab_j", "tab_p", "tab_v", "tab2_k", "tab2_p", "tab2_v")


@dataclass
class CaseData:
    go: torch.Tensor
    x: torch.Tensor
    z1: torch.Tensor
    z2: torch.Tensor
    z3: torch.Tensor
    u1: torch.Tensor
    u3p: torch.Tensor
    u2p: torch.Tensor
    tables: dict

    @classmethod
    def from_pack(cls, inputs, u1, pack, tables):
        go, x, z1, z2, z3 = inputs
        return cls(go, x, z1, z2, z3, u1, pack["u3p"], pack["u2p"], tables)


@dataclass
class RunStats:
    ok_all: bool = True
    max_rel: float = 0.0
    n_cases: int = 0

    def record(self, ok, rel):
        self.ok_all &= ok
        self.max_rel = max(self.max_rel, rel)
        self.n_cases += 1


def make_inputs(n, seed, pack, device, scale=1.0):
    """x/z* /go 随机激活；z* = y@W（真实权重 W）——量级同 golden self_test。"""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, C, D, generator=generator).mul(scale)
    y = torch.zeros(n, 10)
    y[torch.arange(n), torch.randint(0, 10, (n,), generator=generator)] = 1.0
    y = y + 0.05 * torch.randn(n, 10, generator=generator)
    z1 = (y @ pack["w3_flat"]).view(n, K1, C)
    z2 = (y @ pack["w2_flat"]).view(n, K2, C)
    z3 = y @ pack["w1_flat"]
    go = torch.randn(n, C, generator=generator).mul(scale)
    return (tensor.to(device) for tensor in (go, x, z1, z2, z3))


def make_random_u2p(generator, empty_u2p):
    if empty_u2p:
        return torch.zeros(K2, D * D)
    u2p = torch.zeros(K2, D * D)
    for k2 in range(K2):
        for wd in range(D):
            if torch.rand(1, generator=generator).item() < 0.3:
                u2p[k2, wd * D + wd] = torch.randn(1, generator=generator).item() * 0.25
    return u2p


def make_random_tables(seed, density=0.004, empty_u2p=False):
    """随机稀疏表（同密度档）：u3p [368,256] 随机掩码 + u2p 对角（或空）。"""
    generator = torch.Generator().manual_seed(seed)
    u3p = torch.randn(D * K1, D * D, generator=generator) * 0.25
    mask = torch.rand(D * K1, D * D, generator=generator) < density
    u3p = u3p * mask
    u2p = make_random_u2p(generator, empty_u2p)
    u1 = torch.randn(D, generator=generator) * 0.5
    u1 = u1 * (torch.rand(D, generator=generator) < 0.3)
    tables = build_sc_bwd_tables({"u3p": u3p, "u2p": u2p})
    return u3p, u2p, u1, tables


def op_tabs(tables, device):
    return [tables[key].to(device) for key in TABLE_KEYS]


def run_op(go, x, z1, z2, z3, u1, tabs):
    global TOTAL_CALLS
    TOTAL_CALLS += 1
    return BWD_OP(go, x, z1, z2, z3, u1, *tabs)  # [16, M] (v, m)


def gxt_view(out, n):
    """[16, M] → [n, 16, 96]（值视图；集成层最终 permute(1,2,0) 回 [n,96,16]）。"""
    return out.view(D, n, C).permute(1, 0, 2)


def rel_stats(out_v, ref_v):
    difference = (out_v - ref_v).abs()
    max_abs = difference.max().item()
    scale = ref_v.abs().max().item()
    rel = max_abs / max(scale, 1e-9)
    # MERE/MARE（每元素相对误差；分母钳位防 0 除）
    elem_rel = difference / ref_v.abs().clamp_min(1e-6)
    mere = elem_rel.mean().item()
    mare = elem_rel.max().item()
    return max_abs, scale, rel, mere, mare


def check_fp64(case, out_v):
    go64, x64, z164, z264, z364, _ = (
        tensor.detach().cpu()
        for tensor in (case.go, case.x, case.z1, case.z2, case.z3, case.u1)
    )
    ref64 = golden_sc_bwd_components(
        go64,
        x64,
        z164,
        z264,
        z364,
        case.u3p,
        case.u2p,
        case.u1,
        case.tables,
        dtype=torch.float64,
    )[0]
    error64 = (out_v.detach().cpu().double() - ref64).abs().max().item()
    rel64 = error64 / max(ref64.abs().max().item(), 1e-9)
    ok64 = rel64 < 1e-4
    LOGGER.info(
        "    fp64 oracle: max|d|=%.3e rel=%.2e => %s",
        error64,
        rel64,
        "PASS" if ok64 else "FAIL",
    )
    return ok64


def check_case(tag, case, fp64=False):
    tabs = op_tabs(case.tables, DEV)
    out = run_op(case.go, case.x, case.z1, case.z2, case.z3, case.u1, tabs)
    ref = golden_sc_bwd_components(
        case.go,
        case.x,
        case.z1,
        case.z2,
        case.z3,
        case.u3p,
        case.u2p,
        case.u1,
        case.tables,
    )[0]
    torch.npu.synchronize()
    out_v = gxt_view(out, case.x.shape[0])
    max_abs, scale, rel, mere, mare = rel_stats(out_v, ref)
    ok = rel < G_REL_GATE
    LOGGER.info(
        "  %s: max|d|=%.3e scale=%.3e rel=%.2e MERE=%.2e MARE=%.2e => %s",
        tag,
        max_abs,
        scale,
        rel,
        mere,
        mare,
        "PASS" if ok else "FAIL",
    )
    if fp64 and case.x.shape[0] <= 1024:
        ok = check_fp64(case, out_v) and ok
    return ok, rel


def run_real_cases(pack, tables, stats):
    LOGGER.info("== 真实权重表（CG 结构 353 nnz）+ 真实激活构造 ==")
    LOGGER.info(
        "   P=%s (pad %s), P2=%s", tables["P"], tables["tab_j"].numel(), tables["P2"]
    )
    u1_dev = pack["u1"].to(DEV)
    for n in [1, 2, 8, 96, 333, 512, 513, 1024, 4096, 4097]:
        case = CaseData.from_pack(
            make_inputs(n, 1000 + n, pack, DEV), u1_dev, pack, tables
        )
        stats.record(*check_case(f"N={n:5d}", case, fp64=(n in (1, 96, 512))))


def make_noncontiguous_case(n, pack, tables, u1_dev):
    go, x, z1, z2, z3 = make_inputs(n, 2000 + n, pack, DEV)
    xb = torch.zeros(n, C, D + 4, device=DEV)
    xb[:, :, :D] = x
    xnc = xb[:, :, :D]
    z1b = torch.zeros(n, K1 + 3, C, device=DEV)
    z1b[:, :K1, :] = z1
    z1nc = z1b[:, :K1, :]
    gob = torch.zeros(n, C + 8, device=DEV)
    gob[:, :C] = go
    gonc = gob[:, :C]
    return CaseData.from_pack((gonc, xnc, z1nc, z2, z3), u1_dev, pack, tables)


def run_noncontiguous_cases(pack, tables, stats):
    LOGGER.info("== 非连续输入（转置/切片视图——host .contiguous() 守卫） ==")
    u1_dev = pack["u1"].to(DEV)
    for n in [512, 1024]:
        case = make_noncontiguous_case(n, pack, tables, u1_dev)
        stats.record(*check_case(f"N={n:5d} noncontig", case))


def make_random_inputs(seed, n=512):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, C, D, generator=generator)
    z1 = torch.randn(n, K1, C, generator=generator).mul(0.5)
    z2 = torch.randn(n, K2, C, generator=generator).mul(0.5)
    z3 = torch.randn(n, C, generator=generator).mul(0.5)
    go = torch.randn(n, C, generator=generator)
    return (tensor.to(DEV) for tensor in (go, x, z1, z2, z3))


def run_random_cases(stats):
    LOGGER.info("== 随机稀疏表（同密度档 + 边界：空 u2p） ==")
    for seed, empty2 in [(7, False), (8, True), (9, False)]:
        u3p, u2p, u1, tables = make_random_tables(seed, empty_u2p=empty2)
        pack = {"u3p": u3p, "u2p": u2p}
        case = CaseData.from_pack(make_random_inputs(seed), u1.to(DEV), pack, tables)
        tag = f"N={512:5d} seed={seed} P={tables['P']} P2={tables['P2']}"
        stats.record(*check_case(tag, case))


def run_determinism(pack, tables):
    LOGGER.info("== 确定性（同输入 2 连跑逐位一致 + 50 次连续调用稳定） ==")
    go, x, z1, z2, z3 = make_inputs(2048, 31337, pack, DEV)
    u1_dev = pack["u1"].to(DEV)
    tabs = op_tabs(tables, DEV)
    first_output = run_op(go, x, z1, z2, z3, u1_dev, tabs)
    second_output = run_op(go, x, z1, z2, z3, u1_dev, tabs)
    torch.npu.synchronize()
    deterministic = torch.equal(first_output, second_output)
    LOGGER.info("  同输入两次逐位一致: %s", "PASS" if deterministic else "FAIL")
    first = first_output.clone()
    for _ in range(50):
        output = run_op(go, x, z1, z2, z3, u1_dev, tabs)
    torch.npu.synchronize()
    stable = torch.equal(output, first)
    LOGGER.info("  50 次连续调用输出稳定: %s", "PASS" if stable else "FAIL")
    return deterministic and stable


def run_full_pool(pack, tables, stats):
    LOGGER.info("== 满池真实档 N=49972（M=4,797,312，403 结构池单调用/层） ==")
    case = CaseData.from_pack(
        make_inputs(49972, 424242, pack, DEV), pack["u1"].to(DEV), pack, tables
    )
    stats.record(*check_case("N=49972", case))


def main() -> int:
    stats = RunStats()
    pack = build_real_pack()
    tables = build_sc_bwd_tables(pack)
    run_real_cases(pack, tables, stats)
    run_noncontiguous_cases(pack, tables, stats)
    run_random_cases(stats)
    stats.ok_all &= run_determinism(pack, tables)
    run_full_pool(pack, tables, stats)
    passed = stats.ok_all and TOTAL_CALLS >= 50
    LOGGER.info(
        "\n== 汇总: cases=%d calls=%d max_rel=%.2e => %s",
        stats.n_cases,
        TOTAL_CALLS,
        stats.max_rel,
        "ALL PASS" if passed else "FAIL",
    )
    return 0 if passed else 1


def perf_mode() -> int:
    """L4 取证口径：warmup 3 + 20 iters + 末尾单次 sync（隔离计时纪律）。"""
    pack = build_real_pack()
    tables = build_sc_bwd_tables(pack)
    u1_dev = pack["u1"].to(DEV)
    for n in (49972,):
        go, x, z1, z2, z3 = make_inputs(n, 999, pack, DEV)
        tabs = op_tabs(tables, DEV)
        for _ in range(3):
            run_op(go, x, z1, z2, z3, u1_dev, tabs)
        torch.npu.synchronize()
        start = time.perf_counter()
        iters = 20
        for _ in range(iters):
            run_op(go, x, z1, z2, z3, u1_dev, tabs)
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) / iters * 1e3
        mc_a = os.environ.get("CANNBOT_SCBWD_MCA", "640")
        mc_b = os.environ.get("CANNBOT_SCBWD_MCB", "896")
        LOGGER.info(
            "[perf] N=%d McA=%s McB=%s: %.2f ms/call（含输入转置和 Prepare/A/B 三阶段；输入常驻，不含 H2D/D2H）",
            n,
            mc_a,
            mc_b,
            elapsed,
        )
    return 0


def set_mc(mc_a, mc_b):
    os.environ["CANNBOT_SCBWD_MCA"] = str(mc_a)
    os.environ["CANNBOT_SCBWD_MCB"] = str(mc_b)


def sweep_correctness(go, x, z1, z2, z3, u1_dev, tables, ref):
    for mc_a in (256, 384, 512, 640, 704):
        for mc_b in (512, 640, 896, 944):
            set_mc(mc_a, mc_b)
            out = run_op(go, x, z1, z2, z3, u1_dev, op_tabs(tables, DEV))
            torch.npu.synchronize()
            _, _, rel, _, _ = rel_stats(gxt_view(out, 4096), ref)
            LOGGER.info(
                "[sweep] McA=%4d McB=%4d: rel=%.2e %s",
                mc_a,
                mc_b,
                rel,
                "OK" if rel < G_REL_GATE else "BAD",
            )


def sweep_perf(go, x, z1, z2, z3, u1_dev, tables):
    tabs = op_tabs(tables, DEV)
    for mc_a in (256, 384, 512, 640, 704):
        for mc_b in (512, 640, 896, 944):
            set_mc(mc_a, mc_b)
            for _ in range(3):
                run_op(go, x, z1, z2, z3, u1_dev, tabs)
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                run_op(go, x, z1, z2, z3, u1_dev, tabs)
            torch.npu.synchronize()
            elapsed = (time.perf_counter() - start) / 10 * 1e3
            LOGGER.info(
                "[sweep-perf] McA=%4d McB=%4d: %.2f ms/call", mc_a, mc_b, elapsed
            )


def sweep_mode() -> int:
    """P2 Mc 扫描（每个档位带 op-vs-golden 正确性陪跑——WALKTHROUGH F4）。"""
    pack = build_real_pack()
    tables = build_sc_bwd_tables(pack)
    u1_dev = pack["u1"].to(DEV)
    go, x, z1, z2, z3 = make_inputs(4096, 777, pack, DEV)
    ref = golden_sc_bwd_components(
        go, x, z1, z2, z3, pack["u3p"], pack["u2p"], pack["u1"], tables
    )[0]
    torch.npu.synchronize()
    sweep_correctness(go, x, z1, z2, z3, u1_dev, tables, ref)
    go, x, z1, z2, z3 = make_inputs(49972, 999, pack, DEV)
    sweep_perf(go, x, z1, z2, z3, u1_dev, tables)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="mace_sc_bwd op-vs-golden fuzz")
    parser.add_argument("--perf", action="store_true", help="L4 perf microbench")
    parser.add_argument(
        "--sweep", action="store_true", help="P2 Mc sweep（正确性陪跑）"
    )
    args = parser.parse_args()
    if args.sweep:
        raise SystemExit(sweep_mode())
    if args.perf:
        raise SystemExit(perf_mode())
    raise SystemExit(main())
