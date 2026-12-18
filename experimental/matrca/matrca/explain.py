# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Layer 1 kernels: device-batched Shapley attribution and interaction screening.

Instead of explaining samples one coalition at a time on the CPU (as the
``shap`` package does), every coalition of every permutation for every
explained sample is materialised as one large tensor and pushed through the
surrogate in a few big batches. This is the workload that benefits from an
Ascend NPU: tens of thousands to millions of forward passes per analysis.

The estimator is the interventional permutation SHAP with antithetic
permutations (same estimator as ``shap.PermutationExplainer``). For each
permutation the contributions sum exactly to ``f(x) - E_b[f(b)]``.
"""
import numpy as np
import torch

from .device import compute_dtype


def _permutations(d, n_perm, seed):
    """Antithetic permutation matrix [2*ceil(n_perm/2), d] (each permutation and its reverse)."""
    gen = torch.Generator().manual_seed(seed)
    half = max(1, (n_perm + 1) // 2)
    perms = torch.stack([torch.randperm(d, generator=gen) for _ in range(half)])
    return torch.cat([perms, perms.flip(1)], dim=0)


def permutation_shap(model, x_explain, background, n_perm=64, seed=42, chunk_rows=262144):
    """Batched interventional permutation SHAP.

    Args:
        model: object with ``predict_batched(tensor) -> tensor`` (raw units, on its device).
        x_explain: [E, d] array/tensor of samples to explain.
        background: [B, d] array/tensor of background samples.
        n_perm: number of permutations (rounded up to an even number, antithetic pairs).
        chunk_rows: max rows per forward batch (bounds device memory).

    Returns:
        (phi [E, d] numpy, base_value float, n_model_rows int)
    """
    dev = model.device
    dtype = compute_dtype(torch.device(dev))
    x_e = torch.as_tensor(np.asarray(x_explain, dtype=np.float32), device=dev)
    bg = torch.as_tensor(np.asarray(background, dtype=np.float32), device=dev)
    n_e, d = x_e.shape
    n_b = bg.shape[0]
    perms = _permutations(d, n_perm, seed)
    n_p = perms.shape[0]
    # rank[p, j] = position of feature j in permutation p; coalition k contains features with rank < k
    rank = torch.empty_like(perms)
    rank.scatter_(1, perms, torch.arange(d).expand(n_p, d))
    steps = torch.arange(d + 1)
    masks = (rank[:, None, :] < steps[None, :, None]).to(dev)          # [P, d+1, d]
    perms_dev = perms.to(dev)

    rows_per_perm = (d + 1) * n_b
    perm_chunk = max(1, chunk_rows // rows_per_perm)
    phi = torch.zeros(n_e, d, device=dev, dtype=dtype)
    n_rows = 0
    for e in range(n_e):
        x = x_e[e]
        acc = torch.zeros(d, device=dev, dtype=dtype)
        for start in range(0, n_p, perm_chunk):
            m = masks[start:start + perm_chunk]                          # [p, d+1, d]
            p_c = m.shape[0]
            batch = torch.where(m[:, :, None, :], x, bg[None, None, :, :])  # [p, d+1, B, d]
            preds = model.predict_batched(batch.reshape(-1, d)).to(dtype)
            n_rows += batch.shape[0] * batch.shape[1] * n_b
            values = preds.view(p_c, d + 1, n_b).mean(-1)                # v(coalition)
            marg = values[:, 1:] - values[:, :-1]                        # [p, d]
            contrib = torch.zeros(p_c, d, device=dev, dtype=dtype)
            contrib.scatter_(1, perms_dev[start:start + p_c], marg)
            acc += contrib.sum(0)
        phi[e] = acc / n_p
    base = float(model.predict_batched(bg).to(dtype).mean().item())
    return phi.cpu().double().numpy(), base, n_rows


def shap_stability(model, x0, background, scales, n_runs=30, perturb_std=0.01, n_perm=32, seed=42):
    """Coefficient of variation of SHAP values under small input perturbations.

    All ``n_runs`` perturbed copies of ``x0`` are explained in one batched call.
    Only continuous features are perturbed (``scales`` is 0 for categorical ones).

    Returns:
        cv [d] numpy, shap matrix [n_runs, d]
    """
    rng = np.random.RandomState(seed)
    x0 = np.asarray(x0, dtype=np.float64)
    noisy = x0[None, :] + rng.randn(n_runs, x0.shape[0]) * np.asarray(scales)[None, :] * perturb_std
    phi, _, _ = permutation_shap(model, noisy, background, n_perm=n_perm, seed=seed + 1)
    mean_abs = np.abs(phi.mean(0))
    cv = np.where(mean_abs > 1e-10, phi.std(0) / np.maximum(mean_abs, 1e-10), 0.0)
    return cv, phi


def h_statistics(model, x_data, pairs, n_grid=8, max_rows=2000, seed=42):
    """Friedman H² for several feature pairs, each pair evaluated as one device batch.

    Args:
        x_data: [N, d] array used to average partial dependence (subsampled to ``max_rows``).
        pairs: list of (j, k) column indices.

    Returns:
        list of H² values (0 = additive, larger = stronger interaction).
    """
    dev = model.device
    x_np = np.asarray(x_data, dtype=np.float32)
    if len(x_np) > max_rows:
        x_np = x_np[np.random.RandomState(seed).choice(len(x_np), max_rows, replace=False)]
    x = torch.as_tensor(x_np, device=dev)
    n = x.shape[0]
    levels = np.linspace(0.1, 0.9, n_grid)
    out = []
    for j, k in pairs:
        gj = torch.as_tensor(np.quantile(x_np[:, j], levels), dtype=torch.float32, device=dev)
        gk = torch.as_tensor(np.quantile(x_np[:, k], levels), dtype=torch.float32, device=dev)
        # joint grid: [G, G, N, d]
        joint = x.expand(n_grid, n_grid, n, -1).clone()
        joint[..., j] = gj[:, None, None]
        joint[..., k] = gk[None, :, None]
        single_j = x.expand(n_grid, n, -1).clone()
        single_j[..., j] = gj[:, None]
        single_k = x.expand(n_grid, n, -1).clone()
        single_k[..., k] = gk[:, None]
        pd_jk = model.predict_batched(joint.reshape(-1, x.shape[1])).view(n_grid, n_grid, n).mean(-1)
        pd_j = model.predict_batched(single_j.reshape(-1, x.shape[1])).view(n_grid, n).mean(-1)
        pd_k = model.predict_batched(single_k.reshape(-1, x.shape[1])).view(n_grid, n).mean(-1)
        pd_jk = pd_jk.double()
        pd_jk = pd_jk - pd_jk.mean()
        pd_j = pd_j.double() - pd_j.double().mean()
        pd_k = pd_k.double() - pd_k.double().mean()
        resid = pd_jk - pd_j[:, None] - pd_k[None, :]
        denom = float(pd_jk.var(unbiased=False).item())
        out.append(float(resid.var(unbiased=False).item() / denom) if denom > 1e-10 else 0.0)
    return out
