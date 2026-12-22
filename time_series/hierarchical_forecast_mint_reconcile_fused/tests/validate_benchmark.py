# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark HierarchicalForecastMintReconcileFused on Ascend NPU."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
try:
    import torch
except ImportError:
    torch = None
try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_evidence import precision_passed, require_precision_pass
from reference.reference import hierarchical_forecast_mint_reconcile_reference


def timed(fn, warmup: int = 5, repeat: int = 15):
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(repeat):
            start = time.perf_counter()
            out = fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
    return out, {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


class DirectHierarchicalForecastMintReconcile:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libhierarchical_forecast_mint_reconcile_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libhierarchical_forecast_mint_reconcile_kernel.so"
        ctypes.CDLL(str(kernel), ctypes.RTLD_GLOBAL)
        host_p = build_dir / "libhierarchical_forecast_mint_reconcile_host.so"
        if not host_p.is_file():
            host_p = build_dir / "lib" / "libhierarchical_forecast_mint_reconcile_host.so"
        host = ctypes.CDLL(str(host_p))
        self.fn = host.aclnnHierarchicalForecastMintReconcile
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 4 + [ctypes.c_float, ctypes.c_void_p]

    def __call__(
        self,
        y_hat: torch.Tensor,
        w_inv: torch.Tensor,
        sum_mat: torch.Tensor,
        pg_iters: int = 12,
        reg_eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, n_tot = y_hat.shape
        m_bot = sum_mat.shape[1]
        y_rec = torch.empty((batch, n_tot), dtype=torch.float32, device=y_hat.device)
        b_bot = torch.empty((batch, m_bot), dtype=torch.float32, device=y_hat.device)
        wls_loss = torch.empty((batch,), dtype=torch.float32, device=y_hat.device)
        stream = torch.npu.current_stream().npu_stream
        rc = self.fn(
            ctypes.c_void_p(y_hat.data_ptr()),
            ctypes.c_void_p(w_inv.data_ptr()),
            ctypes.c_void_p(sum_mat.data_ptr()),
            ctypes.c_void_p(y_rec.data_ptr()),
            ctypes.c_void_p(b_bot.data_ptr()),
            ctypes.c_void_p(wls_loss.data_ptr()),
            ctypes.c_int64(batch),
            ctypes.c_int64(n_tot),
            ctypes.c_int64(m_bot),
            ctypes.c_int64(pg_iters),
            ctypes.c_float(reg_eps),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnHierarchicalForecastMintReconcile failed: {rc}")
        return y_rec, b_bot, wls_loss


def run_pytorch_reference(
    y_hat: torch.Tensor,
    w_inv: torch.Tensor,
    sum_mat: torch.Tensor,
    pg_iters: int,
    reg_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m_bot = sum_mat.shape[1]
    eye_m = torch.eye(m_bot, dtype=torch.float32, device=y_hat.device).unsqueeze(0)
    sw = sum_mat.unsqueeze(0) * w_inv.unsqueeze(-1)
    h_mat = torch.matmul(sum_mat.t().unsqueeze(0), sw) + reg_eps * eye_m
    g_vec = torch.matmul((w_inv * y_hat).unsqueeze(1), sum_mat).squeeze(1)
    frob = torch.sqrt((h_mat * h_mat).sum(dim=(1, 2)).clamp(min=1e-8))
    eta = (1.0 / frob).unsqueeze(-1)
    chol = torch.linalg.cholesky(h_mat)
    b = torch.clamp(torch.cholesky_solve(g_vec.unsqueeze(-1), chol).squeeze(-1), min=0.0)
    z = b.clone()
    t_mom = 1.0
    for _ in range(pg_iters):
        t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_mom * t_mom) ** 0.5)
        beta = (t_mom - 1.0) / t_next
        t_mom = t_next
        b_prev = b
        grad = torch.bmm(h_mat, z.unsqueeze(-1)).squeeze(-1) - g_vec
        b = torch.clamp(z - eta * grad, min=0.0)
        z = b + beta * (b - b_prev)
    y_rec = torch.matmul(b, sum_mat.t())
    loss = (w_inv * (y_rec - y_hat).pow(2)).sum(dim=-1)
    return y_rec, b, loss


def run_pytorch_strong(
    y_hat: torch.Tensor,
    w_inv: torch.Tensor,
    sum_mat: torch.Tensor,
    pg_iters: int,
    reg_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strong vectorized baseline precomputing S_i*S_j basis and batched inv/bmm FISTA."""
    batch, n_tot = y_hat.shape
    m_bot = sum_mat.shape[1]
    ss_basis = (sum_mat[:, :, None] * sum_mat[:, None, :]).reshape(n_tot, m_bot * m_bot)
    h_mat = torch.matmul(w_inv, ss_basis).reshape(batch, m_bot, m_bot)
    h_mat = h_mat + reg_eps * torch.eye(m_bot, dtype=torch.float32, device=y_hat.device).unsqueeze(0)
    g_vec = torch.matmul(w_inv * y_hat, sum_mat)
    eta = torch.rsqrt((h_mat * h_mat).sum(dim=(1, 2)).clamp(min=1e-8)).unsqueeze(-1)
    b = torch.clamp(torch.bmm(torch.linalg.inv(h_mat), g_vec.unsqueeze(-1)).squeeze(-1), min=0.0)
    z = b
    t_mom = 1.0
    for _ in range(pg_iters):
        t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_mom * t_mom) ** 0.5)
        beta = (t_mom - 1.0) / t_next
        t_mom = t_next
        b_prev = b
        b = torch.clamp(z - eta * (torch.bmm(h_mat, z.unsqueeze(-1)).squeeze(-1) - g_vec), min=0.0)
        z = b + beta * (b - b_prev)
    y_rec = torch.matmul(b, sum_mat.t())
    loss = (w_inv * (y_rec - y_hat).pow(2)).sum(dim=-1)
    return y_rec, b, loss


def build_hierarchy_matrix(n_tot: int, m_bot: int) -> np.ndarray:
    rows = [np.ones((1, m_bot), dtype=np.float32)]
    num_groups = max(1, (n_tot - 1 - m_bot))
    grp_size = max(1, m_bot // num_groups)
    for g in range(num_groups):
        row = np.zeros((1, m_bot), dtype=np.float32)
        s = g * grp_size
        e = min(m_bot, (g + 1) * grp_size if g + 1 < num_groups else m_bot)
        row[0, s:e] = 1.0
        rows.append(row)
    rows.append(np.eye(m_bot, dtype=np.float32))
    return np.vstack(rows)[:n_tot].astype(np.float32)


def create_inputs(config: dict, device: torch.device):
    b, n_tot, m_bot = config["B"], config["N"], config["M"]
    rng = np.random.default_rng(20261116 + b + n_tot * 13 + m_bot * 23)
    sum_mat = build_hierarchy_matrix(n_tot, m_bot)
    b_true = rng.uniform(0.1, 3.0, size=(b, m_bot)).astype(np.float32)
    b_true[:, :2] = np.where(rng.random((b, 2)) < 0.25, -0.3, b_true[:, :2])
    y_hat = (b_true @ sum_mat.T + rng.normal(0.0, 0.25, size=(b, n_tot))).astype(np.float32)
    w_inv = rng.uniform(0.5, 2.0, size=(b, n_tot)).astype(np.float32)
    return tuple(torch.from_numpy(arr).to(device) for arr in (y_hat, w_inv, sum_mat))


def run_case(config: dict, device: torch.device, operator: DirectHierarchicalForecastMintReconcile):
    inputs = create_inputs(config, device)
    iters, eps = config["pg_iters"], config["eps"]
    expected_np = hierarchical_forecast_mint_reconcile_reference(
        *[t.cpu().numpy() for t in inputs], pg_iters=iters, reg_eps=eps
    )
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*inputs, pg_iters=iters, reg_eps=eps)
    torch.npu.synchronize()
    differences = [float((ref - res).abs().max()) for ref, res in zip(expected, actual)]

    _, eager = timed(partial(run_pytorch_reference, *inputs, iters, eps))
    _, strong = timed(partial(run_pytorch_strong, *inputs, iters, eps))
    _, fused = timed(partial(operator, *inputs, pg_iters=iters, reg_eps=eps))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(differences),
            "diff_y_rec": differences[0],
            "diff_b_bot": differences[1],
            "diff_wls_loss": differences[2],
            "passed": precision_passed(differences, 1e-4),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "fused_mint_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/hierarchical_forecast_mint_reconcile_benchmark_910c.json"),
    )
    args = parser.parse_args()
    configs = [
        {"name": "StoreSKU_B512_N12_M8_K12", "B": 512, "N": 12, "M": 8, "pg_iters": 12, "eps": 1e-5},
        {"name": "GridZone_B1024_N16_M10_K12", "B": 1024, "N": 16, "M": 10, "pg_iters": 12, "eps": 1e-5},
        {"name": "SupplyHub_B2048_N20_M12_K12", "B": 2048, "N": 20, "M": 12, "pg_iters": 12, "eps": 1e-5},
        {"name": "GlobalTree_B4096_N24_M16_K12", "B": 4096, "N": 24, "M": 16, "pg_iters": 12, "eps": 1e-5},
    ]
    operator = DirectHierarchicalForecastMintReconcile(args.build_dir)
    results = [run_case(cfg, torch.device("npu:0"), operator) for cfg in configs]
    data = {
        "candidate": "HierarchicalForecastMintReconcileFused",
        "device": torch.npu.get_device_name(0),
        "pytorch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    require_precision_pass(results, 1e-4)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(__name__).info("Saved benchmark results to %s", args.output)


if __name__ == "__main__":
    main()
