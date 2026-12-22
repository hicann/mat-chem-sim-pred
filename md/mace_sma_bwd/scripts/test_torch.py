#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""test_torch.py — mace_sma_bwd（消息链 scatter 融合反传）op-vs-golden 三梯度 fuzz

用法（adaptation 自己的 venv，卡纪律 ASCEND_RT_VISIBLE_DEVICES=1）：
    python scripts/test_torch.py
    python scripts/test_torch.py --perf

验收口径（PLAN M2/M3，DESIGN §6.1；任务门 max rel ≤1e-5 硬上限）：
  * 主门：三梯度 op-vs-fp64-golden（tests/golden_torch.py，CPU 硬钉——MED-4 契约）
    g_rel = max_abs / max(1, max|ref|) ≤ 1e-5，辅报 max_abs / MERE / MARE
    （fp32 求和重排序噪声 ~1e-6 量级预期）
  * 交叉口径：三梯度 op-vs-f32-golden（NPU，index_add_ 归约序差 → 噪声级）
  * 确定性：同输入 3 连跑三梯度逐位一致（零 atomic 设计，结构性成立）
  * 调用计数 ≥ 50（fuzz 组 × 2 轮 + 确定性 + 满池 + 50 连跑）
  * CSR 双路径：缺省自建 / Phase-1 前向 op 产物复用 / storage 偏移视图（guard
    物化兜底路径，DESIGN §2.1）
  * 覆盖：满池形状、4 结构真实形状、空边/单边、全同 receiver/sender、自环
    （snd==rcv）、非连续输入（nf/ea/w/ei 转置视图 + grad_out 行切片视图）、
    O(1e±3) 极值、i32 edge_index、E<N（空段 receiver/sender 行）、大 in-deg 段、
    同 stream 50 连续调用
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
import sys
import time

import torch
import torch_npu  # noqa: F401  (必须 import 以注册 PrivateUse1)

_HERE = os.path.dirname(os.path.abspath(__file__))
_OP_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_TESTS = os.path.abspath(os.path.join(_OP_ROOT, "tests"))
_FWD_OP_ROOT = os.path.abspath(os.path.join(_OP_ROOT, "..", "mace_scatter_mul_add"))
for _p in (_HERE, _TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from golden_torch import (  # noqa: E402
    golden_mace_sma_bwd,
    golden_mace_sma_bwd_fp64,
    error_stats,
)

LIB_PATH = os.path.join(_OP_ROOT, "build", "libmace_sma_bwd_ops.so")
FWD_LIB_PATH = os.path.join(_FWD_OP_ROOT, "build", "libmace_scatter_mul_add_ops.so")
torch.ops.load_library(LIB_PATH)
if os.path.exists(FWD_LIB_PATH):
    torch.ops.load_library(FWD_LIB_PATH)
    HAVE_FWD = True
else:
    HAVE_FWD = False
BWD_OP = torch.ops.npu.mace_sma_bwd
FWD_OP = torch.ops.npu.mace_scatter_mul_add if HAVE_FWD else None
DEV = "npu"

G_REL_GATE = 1e-5  # L1 主门（任务书口径：max rel ≤ 1e-5 硬上限）
TOTAL_CALLS = 0
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaseOptions:
    scale: float = 1.0
    contiguous: bool = True
    idx_dtype: torch.dtype = torch.int64
    snd_mode: str = "random"
    rcv_mode: str = "random"
    go_noncontig: bool = False
    csr_mode: str = "none"
    device: str = DEV


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _make_edge_index(n, e, generator, options):
    if options.snd_mode == "random":
        snd = torch.randint(0, n, (e,), generator=generator)
    elif options.snd_mode == "same":
        snd = torch.full((e,), min(n - 1, 3), dtype=torch.int64)
    else:
        raise ValueError(options.snd_mode)
    if options.rcv_mode == "random":
        rcv = torch.randint(0, n, (e,), generator=generator)
    elif options.rcv_mode == "same":
        rcv = torch.full((e,), min(n - 1, 1), dtype=torch.int64)
    elif options.rcv_mode == "self":
        rcv = snd.clone()
    else:
        raise ValueError(options.rcv_mode)
    return torch.stack((snd, rcv)).to(options.idx_dtype)


def _make_inputs(n, e, seed, options=CaseOptions()):
    g = torch.Generator().manual_seed(seed)
    nf = torch.randn(n, 96, generator=g).mul(options.scale)
    ea = torch.randn(e, 16, generator=g).mul(options.scale)
    w = torch.randn(e, 384, generator=g).mul(options.scale)
    go = torch.randn(n, 1536, generator=g).mul(options.scale)
    ei = _make_edge_index(n, e, g, options)
    if options.device == "npu":
        nf, ea, w, ei, go = (
            nf.to(options.device),
            ea.to(options.device),
            w.to(options.device),
            ei.to(options.device),
            go.to(options.device),
        )
    if not options.contiguous:
        # 非连续视图：转置再转回（stride 非紧凑、值不变）；ei 用 [2, E+1] 切片
        if n > 1:
            nf = nf.t().contiguous().t()
        if e > 1:
            ea = ea.t().contiguous().t()
            w = w.t().contiguous().t()
            ei_host = torch.zeros(
                2, e + 1, dtype=options.idx_dtype, device=options.device
            )
            ei_host[:, :e] = ei
            ei = ei_host[:, :e]
    if options.go_noncontig and n > 1:
        # grad_out 非连续（autograd 上游 slice-zero-pad 展开的形状）：宽行切片视图
        go_big = torch.zeros(n, 1536 + 8, device=options.device)
        go_big[:, :1536] = go
        go = go_big[:, :1536]
    return go, nf, ea, w, ei


def _fwd_csr(nf, ea, w, ei):
    """Phase-1 前向 op 产物（真实 CSR 复用契约样本：同 edge_index 的产出）。"""
    out, off, ce, cs = FWD_OP(nf, ea, w, ei)
    return out, off, ce, cs


def _offset1_views(off, ce, cs, n, e):
    """storage_offset=1 的合法内容视图（触发 host guard 物化兜底路径，§2.1）。"""
    z = torch.zeros(1, dtype=torch.int32, device=off.device)
    off2 = torch.cat((z, off.to(torch.int32)))
    ce2 = torch.cat((z, ce.to(torch.int32)))
    cs2 = torch.cat((z, cs.to(torch.int32)))
    return off2[1:], ce2[1:], cs2[1:]


def _call_op(go, nf, ea, w, ei, csr_mode):
    global TOTAL_CALLS
    if csr_mode == "none":
        out = BWD_OP(go, nf, ea, w, ei)
        TOTAL_CALLS += 1
        return out
    if not HAVE_FWD:
        raise RuntimeError("csr_mode != none requires Phase-1 forward op .so")
    _, off, ce, cs = _fwd_csr(nf, ea, w, ei)
    if csr_mode == "offset1":
        n = nf.shape[0]
        e = ea.shape[0]
        off, ce, cs = _offset1_views(off, ce, cs, n, e)
    out = BWD_OP(go, nf, ea, w, ei, off, ce, cs)
    TOTAL_CALLS += 1
    return out


def _validate_outputs(name, n, e, outputs):
    expected = (("gnf", (n, 96)), ("gw", (e, 384)), ("gy", (e, 16)))
    for (label, shape), got in zip(expected, outputs):
        _require(
            got.shape == shape and got.dtype == torch.float32,
            f"[{name}] {label} shape/dtype wrong: {tuple(got.shape)} {got.dtype}",
        )


def _evaluate_outputs(outputs):
    all_ok = True
    lines = []
    for oname, got, r32, r64 in outputs:
        s64 = error_stats(r64, got.cpu())
        s32 = error_stats(r32, got)
        all_ok &= s64["g_rel"] <= G_REL_GATE
        lines.append(
            f"{oname}: g_rel={s64['g_rel']:.3e} mere={s64['mere']:.3e} "
            f"mare={s64['mare']:.3e}(vs64) max|op-f32g|={s32['max_abs']:.3e}"
        )
    return all_ok, lines


def _log_case_summary(name, n, e, options, lines, all_ok):
    LOGGER.info(
        f"[{name}] N={n} E={e} scale={options.scale:g} "
        f"contig={options.contiguous} go_nc={options.go_noncontig} "
        f"idx={str(options.idx_dtype).split('.')[-1]} snd={options.snd_mode} "
        f"rcv={options.rcv_mode} csr={options.csr_mode}"
    )
    for line in lines:
        LOGGER.info(f"    {line} -> {'PASS' if all_ok else 'FAIL'}")


def _log_worst_diffs(outputs):
    for oname, got, _, r64 in outputs:
        bad = (r64.cpu() - got.cpu()).abs().flatten()
        idx = bad.argmax().item()
        LOGGER.info(
            f"    [{oname}] worst abs diff {bad[idx].item():.3e} at flat[{idx}] "
            f"ref={r64.flatten()[idx].item():.6e} got={got.flatten()[idx].item():.6e}"
        )


def run_case(name, n, e, seed, options=CaseOptions()):
    go, nf, ea, w, ei = _make_inputs(n, e, seed, options)
    gnf, gw, gy = _call_op(go, nf, ea, w, ei, options.csr_mode)
    _validate_outputs(name, n, e, (gnf, gw, gy))

    # 主门使用 CPU fp64 golden；f32 golden 提供归约顺序差异的交叉口径。
    ref64 = golden_mace_sma_bwd_fp64(go, nf, ea, w, ei)
    ref32 = golden_mace_sma_bwd(go, nf, ea, w, ei)
    outputs = (
        ("gnf", gnf, ref32[0], ref64[0]),
        ("gw", gw, ref32[1], ref64[1]),
        ("gy", gy, ref32[2], ref64[2]),
    )
    all_ok, lines = _evaluate_outputs(outputs)
    _log_case_summary(name, n, e, options, lines, all_ok)
    if not all_ok:
        _log_worst_diffs(outputs)
    return all_ok


def run_determinism(n, e, seed, csr_mode="none"):
    global TOTAL_CALLS
    go, nf, ea, w, ei = _make_inputs(n, e, seed)
    outs = []
    for _ in range(3):
        gnf, gw, gy = _call_op(go, nf, ea, w, ei, csr_mode)
        TOTAL_CALLS += 0  # counted in _call_op
        outs.append((gnf.clone(), gw.clone(), gy.clone()))
    ok = all(torch.equal(outs[0][j], outs[k][j]) for k in (1, 2) for j in range(3))
    LOGGER.info(
        f"[determinism] N={n} E={e} csr={csr_mode} 3-run bitwise identical: "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return ok


def run_stream50():
    global TOTAL_CALLS
    n, e = 37, 300
    go, nf, ea, w, ei = _make_inputs(n, e, 777)
    ref64 = golden_mace_sma_bwd_fp64(go, nf, ea, w, ei)
    first = None
    worst_rel = 0.0
    ok = True
    for _ in range(50):
        gnf, gw, gy = _call_op(go, nf, ea, w, ei, "none")
        if first is None:
            first = (gnf.clone(), gw.clone(), gy.clone())
        else:
            if not (
                torch.equal(first[0], gnf)
                and torch.equal(first[1], gw)
                and torch.equal(first[2], gy)
            ):
                ok = False
                break
        for j, ref in enumerate(ref64):
            s = error_stats(ref, [gnf, gw, gy][j].cpu())
            worst_rel = max(worst_rel, s["g_rel"])
    ok &= worst_rel <= G_REL_GATE
    LOGGER.info(
        f"[stream-50] 50 sequential calls on current stream: bitwise-stable={ok} "
        f"worst g_rel(vs fp64)={worst_rel:.3e} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def run_aclnn_stress():
    """TASK_QUEUE 竞态压力档：每次 op 调用前交错 3 个 aclnn 算子（R4，Phase-1 同款）。"""
    global TOTAL_CALLS
    n, e = 496, 9388
    go, nf, ea, w, ei = _make_inputs(n, e, 888)
    ref64 = golden_mace_sma_bwd_fp64(go, nf, ea, w, ei)
    ok = True
    worst = 0.0
    for _ in range(6):
        # 交错 aclnn（sort/searchsorted/add —— 与 CSR 构建同族）
        _ = torch.sort(torch.randn(n, device=DEV), stable=True)
        _ = torch.searchsorted(
            torch.randn(1000, device=DEV), torch.randn(100, device=DEV)
        )
        _ = torch.randn(e, device=DEV) + 1.0
        gnf, gw, gy = _call_op(go, nf, ea, w, ei, "none")
        for j, ref in enumerate(ref64):
            s = error_stats(ref, [gnf, gw, gy][j].cpu())
            worst = max(worst, s["g_rel"])
    ok = worst <= G_REL_GATE
    LOGGER.info(
        f"[aclnn-stress] 6 calls with 3 interleaved aclnn each: worst g_rel={worst:.3e} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def run_perf():
    """满池 microbench：warmup 3 + 计时 10，sync 只在计时边界。

    输入常驻 Device，各计时段包含 lambda 内显式 CSR 构建或复用路径；不含 H2D/D2H。
    """
    n, e = 49972, 924148
    LOGGER.info(f"[perf] full-pool shape N={n} E={e} (MACE-OFF23 small 满池)")
    go, nf, ea, w, ei = _make_inputs(n, e, 1234)
    iters = 10

    def bench(fn, label):
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        dt = (time.perf_counter() - t0) / iters
        LOGGER.info(f"[perf] {label}: {dt * 1e3:.2f} ms/layer (avg of {iters})")
        return dt

    bench(lambda: BWD_OP(go, nf, ea, w, ei), "fused bwd (CSR self-built)")
    if HAVE_FWD:
        _, off, ce, cs = _fwd_csr(nf, ea, w, ei)
        bench(lambda: BWD_OP(go, nf, ea, w, ei, off, ce, cs), "fused bwd (CSR reused)")
        # 前向 op 同口径复跑（fwd+bwd 合计口径的锚点，Phase-1 基线 12.59）
        bench(lambda: FWD_OP(nf, ea, w, ei), "fused fwd")
        bench(
            lambda: (FWD_OP(nf, ea, w, ei), BWD_OP(go, nf, ea, w, ei, off, ce, cs)),
            "fused fwd+bwd",
        )
    # 参考链（golden f32 = eager 等价数学，NPU）：L4 速度比参考
    bench(
        lambda: golden_mace_sma_bwd(go, nf, ea, w, ei), "golden eager chain (f32, NPU)"
    )


def _case_specs():
    return [
        ("empty-e", 4, 0, 1, {}),
        ("single", 1, 1, 2, {}),
        ("tiny", 2, 7, 3, {}),
        ("n7-e9", 7, 9, 4, {}),
        ("n8-e8", 8, 8, 5, {}),
        ("n9-e16", 9, 16, 6, {}),
        ("n16-e64", 16, 64, 7, {}),
        ("small-37-300", 37, 300, 10, {}),
        ("e-lt-n", 500, 60, 11, {}),
        ("real-4struct", 496, 9388, 12, {}),
        ("dense-1k", 1000, 50000, 13, {}),
        ("mid-2k", 2000, 40000, 14, {}),
        ("all-same-rcv", 4, 2000, 15, {"rcv_mode": "same"}),
        ("all-same-snd", 300, 1500, 16, {"snd_mode": "same"}),
        ("self-loops", 200, 800, 17, {"rcv_mode": "self"}),
        ("big-in-deg", 10, 2000, 18, {"rcv_mode": "same"}),
        ("non-contig", 37, 300, 19, {"contiguous": False}),
        ("go-noncontig", 37, 300, 25, {"go_noncontig": True}),
        ("idx-i32", 37, 300, 20, {"idx_dtype": torch.int32}),
        (
            "idx-i32-noncontig",
            496,
            9388,
            21,
            {"idx_dtype": torch.int32, "contiguous": False},
        ),
        ("extreme-1e3", 37, 300, 22, {"scale": 1e3}),
        ("extreme-1e-3", 37, 300, 23, {"scale": 1e-3}),
        ("csr-reuse", 496, 9388, 24, {"csr_mode": "reuse"}),
        ("csr-reuse-nc", 37, 300, 26, {"csr_mode": "reuse", "contiguous": False}),
        ("csr-offset1", 37, 300, 27, {"csr_mode": "offset1"}),
        ("csr-offset1-mid", 2000, 40000, 28, {"csr_mode": "offset1"}),
    ]


def _run_fuzz_cases(cases):
    all_ok = True
    for name, n, e, seed, kwargs in cases:
        all_ok &= run_case(name, n, e, seed, CaseOptions(**kwargs))
    for name, n, e, seed, kwargs in cases:
        all_ok &= run_case(name + "-r2", n, e, seed + 500, CaseOptions(**kwargs))
    return all_ok


def _run_supplemental_cases():
    all_ok = run_determinism(496, 9388, 99)
    all_ok &= run_determinism(37, 300, 98)
    if HAVE_FWD:
        all_ok &= run_determinism(496, 9388, 97, csr_mode="reuse")
    all_ok &= run_case("fullpool", 49972, 924148, 4321)
    all_ok &= run_case(
        "fullpool-csr", 49972, 924148, 4322, CaseOptions(csr_mode="reuse")
    )
    all_ok &= run_stream50()
    all_ok &= run_aclnn_stress()
    return all_ok


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf", action="store_true", help="附加满池 microbench")
    args = ap.parse_args()
    _require(torch.npu.is_available(), "NPU not available (import torch_npu first)")

    all_ok = _run_fuzz_cases(_case_specs())
    all_ok &= _run_supplemental_cases()
    LOGGER.info(f"\nTOTAL op invocations: {TOTAL_CALLS} (gate >= 50)")
    if args.perf:
        run_perf()
    if all_ok:
        LOGGER.info("ALL CASES PASS")
        return 0
    LOGGER.info("SOME CASES FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
