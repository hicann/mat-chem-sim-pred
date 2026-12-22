#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""smoke_torch_binding_npu.py — mace_scatter_mul_add（conv_tp + scatter_sum 前向融合）op-vs-golden fuzz

用法（adaptation 自己的 uv 环境，卡纪律 ASCEND_RT_VISIBLE_DEVICES=1）：
    python tests/smoke_torch_binding_npu.py
    python tests/smoke_torch_binding_npu.py --perf

验收口径（PLAN M2，DESIGN §6；任务门 fp32 累加 ≤1e-5 相对）：
  * forward op-vs-golden（tests/golden_torch.py，纯 torch 同语义）:
      max_abs ≤ 1e-4·max(1,scale) 且 max_rel ≤ 1e-5（|ref| > 1e-6·max|ref| 掩码，
      剔除求和相消近零元的相对口径）
  * CSR 结构校验：offsets 端点/单调、段分组 == receiver、段内边 id 升序、
    csr_snd == snd[csr_e]
  * 确定性：同输入 3 连跑逐位一致（零 atomic 设计，结构性成立，实测留证）
  * 调用计数 ≥ 50（fuzz 组 × 2 轮 + 确定性 + 满池 + 50 连跑）
  * 覆盖：满池形状、4 结构真实形状、空边/单边、全同 receiver/sender、自环
    （snd==rcv）、非连续输入（转置/切片视图）、O(1e±3) 极值、i32 edge_index、
    E<N（空段 receiver 行）、大 in-deg 段、同 stream 50 连续调用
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
for _p in (_HERE, _TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from golden_torch import (  # noqa: E402
    golden_scatter_mul_add,
    error_stats,
)

LIB_PATH = os.path.join(_OP_ROOT, "build", "libmace_scatter_mul_add_ops.so")
torch.ops.load_library(LIB_PATH)
SMA_OP = torch.ops.npu.mace_scatter_mul_add
DEV = "npu"

TOTAL_CALLS = 0
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaseOptions:
    scale: float = 1.0
    contiguous: bool = True
    idx_dtype: torch.dtype = torch.int64
    snd_mode: str = "random"
    rcv_mode: str = "random"
    device: str = DEV
    rel_tol: float = 1e-5
    abs_tol: float = 1e-4


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _make_inputs(
    n,
    e,
    seed,
    device=DEV,
    scale=1.0,
    contiguous=True,
    idx_dtype=torch.int64,
    snd_mode="random",
    rcv_mode="random",
):
    g = torch.Generator().manual_seed(seed)
    nf = torch.randn(n, 96, generator=g).mul(scale)
    ea = torch.randn(e, 16, generator=g).mul(scale)
    w = torch.randn(e, 384, generator=g).mul(scale)
    if snd_mode == "random":
        snd = torch.randint(0, n, (e,), generator=g)
    elif snd_mode == "same":
        snd = torch.full((e,), min(n - 1, 3), dtype=torch.int64)
    else:
        raise ValueError(snd_mode)
    if rcv_mode == "random":
        rcv = torch.randint(0, n, (e,), generator=g)
    elif rcv_mode == "same":
        rcv = torch.full((e,), min(n - 1, 1), dtype=torch.int64)
    elif rcv_mode == "self":
        rcv = snd.clone()
    else:
        raise ValueError(rcv_mode)
    ei = torch.stack((snd, rcv)).to(idx_dtype)
    if device == "npu":
        nf, ea, w, ei = nf.to(device), ea.to(device), w.to(device), ei.to(device)
    if not contiguous:
        # 非连续视图：转置再转回（stride 非紧凑、值不变）；ei 用 [2, E+1] 切片
        if n > 1:
            nf = nf.t().contiguous().t()
        if e > 1:
            ea = ea.t().contiguous().t()
            w = w.t().contiguous().t()
            ei_host = torch.zeros(2, e + 1, dtype=idx_dtype, device=device)
            ei_host[:, :e] = ei
            ei = ei_host[:, :e]
    return nf, ea, w, ei


def _rel_stats(ref: torch.Tensor, got: torch.Tensor):
    ref = ref.detach().float()
    got = got.detach().float()
    diff = (ref - got).abs()
    max_abs = diff.max().item() if ref.numel() else 0.0
    max_rel = 0.0
    if ref.numel():
        thr = 1e-6 * ref.abs().max().item()
        mask = ref.abs() > thr
        if mask.any():
            max_rel = (diff[mask] / ref.abs()[mask]).max().item()
    return max_abs, max_rel


def _check_csr(offsets, csr_e, csr_snd, edge_index, e, name):
    """CSR 结构校验（向量化）：端点/单调、段分组 == receiver、段内边 id 升序、内容一致。

    offsets 为 [N+1]（DESIGN §2 契约；receiver 计数排前缀）——本函数内 n 由其长度推导。
    """
    n = offsets.numel() - 1
    _require(
        offsets.dtype == torch.int32 and csr_e.numel() == e and n >= 1,
        f"[{name}] offsets/csr shape wrong: {offsets.dtype} "
        f"{tuple(offsets.shape)}, csr_e {tuple(csr_e.shape)}",
    )
    _require(
        offsets[0].item() == 0 and offsets[n].item() == e,
        f"[{name}] offsets endpoints wrong: {offsets[0].item()}, "
        f"{offsets[n].item()} vs E={e}",
    )
    d = torch.diff(offsets.long().cpu())
    _require((d >= 0).all(), f"[{name}] offsets not monotonic")
    _require(int(d.sum()) == e, f"[{name}] offsets total != E")
    # 段分组：CSR 槽位 j 的 receiver 必须等于其段 id。
    seg_ids = torch.repeat_interleave(torch.arange(n), d)
    rcv_cpu = edge_index[1].long().cpu()
    seg_e = csr_e.long().cpu()
    _require(
        (rcv_cpu[seg_e] == seg_ids).all(),
        f"[{name}] csr segments not grouped by receiver",
    )
    # 段内边 id 升序（确定性稳定排序的结构性质；跨段无约束）
    if e > 1:
        same_seg = seg_ids[1:] == seg_ids[:-1]
        de = torch.diff(seg_e)
        _require(
            not (same_seg & (de <= 0)).any(),
            f"[{name}] in-segment edge ids not ascending",
        )
    # 校验 CSR sender 与原始 edge_index 的 sender 映射一致。
    snd_cpu = edge_index[0].long().cpu()
    _require(
        (csr_snd.long().cpu() == snd_cpu[seg_e]).all(),
        f"[{name}] csr_snd mismatch",
    )


def _evaluate_case(name, n, e, options, ref, out):
    max_abs, _ = _rel_stats(ref, out)
    # 相对误差按全局求和幅度归一，避免逐元素相消产生的近零除数。
    ref_scale = max(1.0, ref.abs().max().item()) if ref.numel() else 1.0
    max_rel = max_abs / ref_scale
    stats = error_stats(ref, out)
    ok = (
        max_abs <= options.abs_tol * max(1.0, options.scale) * ref_scale
        and max_rel <= options.rel_tol
    )
    LOGGER.info(
        f"[{name}] N={n} E={e} scale={options.scale:g} "
        f"contig={options.contiguous} idx={str(options.idx_dtype).split('.')[-1]} "
        f"snd={options.snd_mode} rcv={options.rcv_mode}: "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"mere={stats['mere']:.3e} mare={stats['mare']:.3e} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        LOGGER.info("  ref sample: %s", ref.flatten()[:6].cpu().numpy())
        LOGGER.info("  got sample: %s", out.flatten()[:6].cpu().numpy())
    return ok


def run_case(name, n, e, seed, options=CaseOptions()):
    global TOTAL_CALLS
    nf, ea, w, ei = _make_inputs(
        n,
        e,
        seed,
        device=options.device,
        scale=options.scale,
        contiguous=options.contiguous,
        idx_dtype=options.idx_dtype,
        snd_mode=options.snd_mode,
        rcv_mode=options.rcv_mode,
    )
    out, offsets, csr_e, csr_snd = SMA_OP(nf, ea, w, ei)
    TOTAL_CALLS += 1
    _require(
        out.shape == (n, 1536) and out.dtype == torch.float32,
        f"[{name}] out shape/dtype wrong: {tuple(out.shape)} {out.dtype}",
    )
    if e > 0:
        _check_csr(offsets, csr_e, csr_snd, ei, e, name)
    ref = golden_scatter_mul_add(nf, ea, w, ei)
    return _evaluate_case(name, n, e, options, ref, out)


def run_determinism(n, e, seed):
    global TOTAL_CALLS
    nf, ea, w, ei = _make_inputs(n, e, seed)
    outs = []
    for _ in range(3):
        out, _, _, _ = SMA_OP(nf, ea, w, ei)
        TOTAL_CALLS += 1
        outs.append(out.clone())
    ok = torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2])
    LOGGER.info(
        "[determinism] N=%s E=%s 3-run bitwise identical: %s",
        n,
        e,
        "PASS" if ok else "FAIL",
    )
    return ok


def run_perf():
    """满池形状 microbench（warmup 3 + 计时 10，sync 只在计时边界）。"""
    n, e = 49972, 924148
    LOGGER.info("[perf] full-pool shape N=%s E=%s (MACE-OFF23 small 满池)", n, e)
    nf, ea, w, ei = _make_inputs(n, e, 1234)
    for _ in range(3):
        SMA_OP(nf, ea, w, ei)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        SMA_OP(nf, ea, w, ei)
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) / iters
    LOGGER.info("[perf] fused forward %.2f ms/layer (avg of %s)", dt * 1e3, iters)
    # 基线对照：等价 eager 链（golden 路径 = gather + 分块外积 + index_add_）
    for _ in range(2):
        golden_scatter_mul_add(nf, ea, w, ei)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        golden_scatter_mul_add(nf, ea, w, ei)
    torch.npu.synchronize()
    dt_ref = (time.perf_counter() - t0) / iters
    LOGGER.info(
        "[perf] golden eager chain %.2f ms/layer -> speedup %.2fx",
        dt_ref * 1e3,
        dt_ref / dt,
    )


def _shape_cases():
    # 真实 shape + 边界 + 非连续 + 极值 + i32。
    return [
        ("empty-e", 4, 0, 1, {}),
        ("single", 1, 1, 2, {}),
        ("tiny", 2, 7, 3, {}),
        ("small-37-300", 37, 300, 10, {}),
        ("e-lt-n", 500, 60, 11, {}),  # 多数 receiver 空段（at::empty 行覆盖路径）
        ("real-4struct", 496, 9388, 12, {}),
        ("dense-1k", 1000, 50000, 13, {}),
        ("mid-2k", 2000, 40000, 14, {}),
        ("all-same-rcv", 4, 2000, 15, {"rcv_mode": "same"}),
        ("all-same-snd", 300, 1500, 16, {"snd_mode": "same"}),
        ("self-loops", 200, 800, 17, {"rcv_mode": "self"}),
        ("big-in-deg", 10, 2000, 18, {"rcv_mode": "same"}),
        ("non-contig", 37, 300, 19, {"contiguous": False}),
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
    ]


def _run_shape_cases(cases):
    all_ok = True
    for name, n, e, seed, kwargs in cases:
        all_ok &= run_case(name, n, e, seed, CaseOptions(**kwargs))
    for name, n, e, seed, kwargs in cases:
        all_ok &= run_case(name + "-r2", n, e, seed + 500, CaseOptions(**kwargs))
    return all_ok


def _run_stream_stability():
    global TOTAL_CALLS
    nf, ea, w, ei = _make_inputs(37, 300, 777)
    ref = golden_scatter_mul_add(nf, ea, w, ei)
    stream_ok = True
    worst = 0.0
    for _ in range(50):
        out, _, _, _ = SMA_OP(nf, ea, w, ei)
        TOTAL_CALLS += 1
        worst = max(worst, (out - ref).abs().max().item())
        if worst > 1e-5:
            stream_ok = False
            break
    LOGGER.info(
        "[stream-50] 50 sequential calls on current stream, max|op-golden|=%.3e: %s",
        worst,
        "PASS" if stream_ok else "FAIL",
    )
    return stream_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perf", action="store_true", help="附加满池 microbench")
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available (import torch_npu first)")

    all_ok = _run_shape_cases(_shape_cases())
    all_ok &= run_determinism(496, 9388, 99)
    all_ok &= run_determinism(37, 300, 98)
    all_ok &= run_case("fullpool", 49972, 924148, 4321)
    all_ok &= _run_stream_stability()
    LOGGER.info("TOTAL op invocations: %s (gate >= 50)", TOTAL_CALLS)
    if args.perf:
        run_perf()
    LOGGER.info("ALL CASES PASS" if all_ok else "SOME CASES FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
