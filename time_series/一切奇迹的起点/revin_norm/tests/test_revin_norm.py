# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import warnings
import numpy as np

RN_CASES = [
    {
        "id": "01",
        "name": "hand_calc",
        "seed": 0,
        "params": {"B": 1, "L": 2, "C": 1, "affine": False, "x_mode": "given", "values": [[[1.0], [3.0]]]},
    },
    {
        "id": "02",
        "name": "main_batch_c4",
        "seed": 1,
        "params": {"B": 8, "L": 512, "C": 4, "affine": False, "x_mode": "random"},
    },
    {
        "id": "03",
        "name": "constant_series",
        "seed": 2,
        "params": {"B": 2, "L": 3, "C": 2, "affine": False, "x_mode": "constant", "value": 2.0},
    },
    {
        "id": "04",
        "name": "one_valid_point",
        "seed": 3,
        "params": {"B": 4, "L": 2, "C": 2, "affine": False, "x_mode": "one_valid", "value": 3.0},
    },
    {
        "id": "05",
        "name": "nan_propagation",
        "seed": 4,
        "params": {
            "B": 2,
            "L": 3,
            "C": 2,
            "affine": False,
            "x_mode": "given",
            "values": [[[1.0], [0.0], [3.0]]],
            "nan_rows": [1],
        },
    },
    {
        "id": "06",
        "name": "roundtrip_restore",
        "seed": 5,
        "params": {"B": 4, "L": 32, "C": 2, "affine": False, "x_mode": "random"},
    },
    {
        "id": "07",
        "name": "affine_params",
        "seed": 6,
        "params": {"B": 2, "L": 16, "C": 3, "affine": True, "gamma": 2.0, "beta": 1.0, "x_mode": "random"},
    },
    {
        "id": "08",
        "name": "all_nan_channel",
        "seed": 7,
        "params": {"B": 2, "L": 8, "C": 2, "affine": False, "x_mode": "nan_channel", "nan_channel": 0},
    },
    {
        "id": "09",
        "name": "large_batch_short_l3",
        "seed": 8,
        "params": {"B": 4096, "L": 3, "C": 2, "affine": False, "x_mode": "random_walk"},
    },
    {
        "id": "10",
        "name": "full_scale_c1_512",
        "seed": 9,
        "params": {"B": 4096, "L": 512, "C": 1, "affine": False, "x_mode": "random"},
    },
    {
        "id": "11",
        "name": "long_seq_c64",
        "seed": 10,
        "params": {"B": 2, "L": 4096, "C": 64, "affine": False, "x_mode": "random"},
    },
    {
        "id": "12",
        "name": "large_amplitude",
        "seed": 11,
        "params": {"B": 2, "L": 64, "C": 2, "affine": False, "x_mode": "large", "amp": 1000000.0},
    },
    {
        "id": "13",
        "name": "small_std_boundary",
        "seed": 12,
        "params": {"B": 2, "L": 32, "C": 2, "affine": False, "x_mode": "small_std", "std": 1e-06},
    },
    {
        "id": "14",
        "name": "len1_series",
        "seed": 13,
        "params": {"B": 8, "L": 1, "C": 3, "affine": False, "x_mode": "random"},
    },
    {
        "id": "15",
        "name": "unaligned_channels",
        "seed": 14,
        "params": {"B": 5, "L": 7, "C": 3, "affine": False, "x_mode": "random"},
    },
]


def rn_ref_numpy(x, eps=1e-5, affine=False, gamma=None, beta=None):
    arr = np.asarray(x, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_val = np.nanmean(arr, axis=1, keepdims=True)
        std_val = np.sqrt(np.nanmean((arr - mean_val) ** 2, axis=1, keepdims=True))
    y_val = (arr - mean_val) / (std_val + eps)
    zero_mask = np.broadcast_to(std_val == 0, y_val.shape) & ~np.isnan(arr)
    y_val = np.where(zero_mask, 0.0, y_val)
    if affine:
        y_val = y_val * gamma + beta
    return (
        y_val.astype(np.float32),
        mean_val[:, 0, :].astype(np.float32),
        std_val[:, 0, :].astype(np.float32),
    )


def _rn_scalar_series(series, eps, g_v, b_v):
    valid = ~np.isnan(series)
    cnt = int(np.sum(valid))
    if cnt == 0:
        return np.full_like(series, np.nan), np.float32(np.nan), np.float32(np.nan)
    mean_v = float(np.sum(series[valid], dtype=np.float64) / cnt)
    diff = series[valid].astype(np.float64) - mean_v
    std_v = float(np.sqrt(np.sum(diff * diff) / cnt))
    denom = std_v + float(eps)
    scale = 0.0 if (std_v == 0.0 or denom == 0.0) else (1.0 / denom)
    out = np.full_like(series, np.nan)
    for t_idx in range(series.shape[0]):
        if valid[t_idx]:
            normed = (float(series[t_idx]) - mean_v) * scale
            out[t_idx] = np.float32(normed * g_v + b_v)
    return out, np.float32(mean_v), np.float32(std_v)


def rn_ref_scalar_two_pass(x, eps=1e-5, affine=False, gamma=None, beta=None):
    arr = np.asarray(x, dtype=np.float32)
    b_dim, l_dim, c_dim = arr.shape
    y_out = np.full((b_dim, l_dim, c_dim), np.nan, dtype=np.float32)
    m_out = np.full((b_dim, c_dim), np.nan, dtype=np.float32)
    s_out = np.full((b_dim, c_dim), np.nan, dtype=np.float32)
    for b_idx in range(b_dim):
        for c_idx in range(c_dim):
            g_v = float(gamma[c_idx]) if affine else 1.0
            b_v = float(beta[c_idx]) if affine else 0.0
            y_ser, m_v, s_v = _rn_scalar_series(arr[b_idx, :, c_idx], eps, g_v, b_v)
            y_out[b_idx, :, c_idx] = y_ser
            m_out[b_idx, c_idx] = m_v
            s_out[b_idx, c_idx] = s_v
    return y_out, m_out, s_out


def _rn_gen_x_array(pr, rng, shape):
    mode = pr["x_mode"]
    if mode == "given":
        base = np.asarray(pr["values"], np.float32)
        x = np.broadcast_to(base, shape).astype(np.float32).copy()
        for t_idx in pr.get("nan_rows", []):
            x[:, t_idx, :] = np.nan
        return x
    if mode == "random":
        return rng.standard_normal(shape, dtype=np.float32)
    if mode == "constant":
        return np.full(shape, pr["value"], np.float32)
    if mode == "one_valid":
        x = np.full(shape, pr["value"], np.float32)
        x[:, 0, :] = np.nan
        return x
    if mode == "nan_channel":
        x = rng.standard_normal(shape, dtype=np.float32)
        x[:, :, pr["nan_channel"]] = np.nan
        return x
    if mode == "random_walk":
        return np.cumsum(rng.standard_normal(shape, dtype=np.float32), axis=1)
    if mode == "large":
        sign = np.where(rng.random(shape) < 0.5, -1.0, 1.0)
        return (sign * pr["amp"]).astype(np.float32)
    if mode == "small_std":
        return (rng.standard_normal(shape) * pr["std"]).astype(np.float32)
    raise ValueError(f"unknown mode {mode}")


def rn_build_case(case):
    pr = case["params"]
    rng = np.random.default_rng(case["seed"])
    b_dim, l_dim, c_dim = pr["B"], pr["L"], pr["C"]
    x = _rn_gen_x_array(pr, rng, (b_dim, l_dim, c_dim))
    gamma = np.full(c_dim, pr.get("gamma", 1.0), np.float32)
    beta = np.full(c_dim, pr.get("beta", 0.0), np.float32)
    return x, gamma, beta, 1e-5, pr["affine"]


def _rn_match_small_route(b_dim, l_dim, c_dim, affine, total):
    if not affine and 2 <= l_dim <= 3 and b_dim * c_dim <= 8:
        if total <= 64:
            return "tiny_s23"
    is_pow2 = (l_dim & (l_dim - 1)) == 0
    if not affine and c_dim == 2 and is_pow2:
        ok_dim = 8 <= l_dim <= 64 and b_dim <= 8 and total <= 512
        if ok_dim and (l_dim > 8 or b_dim <= 4):
            return "small_c2"
    if total <= 512 and b_dim * c_dim <= 128 and c_dim <= 64:
        return "small_pack"
    return None


def _rn_match_large_route(b_dim, l_dim, c_dim, affine, die_cap, cap_w):
    if not affine and l_dim == 3 and c_dim == 2:
        ok_b = b_dim >= 256 and (b_dim & 15) == 0
        b_chunks = b_dim >> 4
        nw = max(1, min(b_chunks, die_cap))
        max_nb = ((b_chunks // nw) + (1 if (b_chunks % nw) > 0 else 0)) << 4
        if ok_b and max_nb <= 256:
            return "short_l3c2"
    if c_dim == 4 and b_dim >= 4 and (b_dim & 3) == 0:
        b_el = l_dim * 4
        ok_el = (b_dim >> 1) <= die_cap and 128 <= b_el <= 4096
        if ok_el and (b_el & 63) == 0:
            return "batch_c4_fused"
    if c_dim == 1 and l_dim == 512 and b_dim >= 16:
        n_chk = b_dim >> 4
        nw = max(1, min(n_chk, cap_w))
        if (b_dim & 15) == 0 and (((n_chk + nw - 1) // nw) << 4) <= 256:
            return "c1_rows512"
    if c_dim == 64 and 1 <= b_dim <= 8 and l_dim >= 512:
        strips = min(cap_w // b_dim, 16)
        min_r = l_dim // max(1, strips)
        max_r = (l_dim + max(1, strips) - 1) // max(1, strips)
        ok_r = strips >= 2 and min_r >= 128 and max_r <= 416
        if ok_r and b_dim * strips * 128 <= (max_r >> 2) * 64:
            return "longL_c64"
    return "general"


def rn_select_route_py(b_dim, l_dim, c_dim, eps, affine, avail=40):
    total = b_dim * l_dim * c_dim
    nbytes = total * 4
    die_cap = min(avail >> 1, 20) if avail >= 2 else 1
    if l_dim == 1 and total <= 8192 and c_dim <= 256:
        return "len1"
    if eps <= 0.0:
        return "general"
    small = _rn_match_small_route(b_dim, l_dim, c_dim, affine, total)
    if small is not None:
        return small
    cap_w = die_cap if (1 << 20) <= nbytes <= (16 << 20) else min(avail, 40)
    return _rn_match_large_route(b_dim, l_dim, c_dim, affine, die_cap, cap_w)


def test_revin_norm_all_cases():
    for case in RN_CASES:
        x, gamma, beta, eps, affine = rn_build_case(case)
        b_dim, l_dim, c_dim = x.shape
        y_np, m_np, s_np = rn_ref_numpy(x, eps=eps, affine=affine, gamma=gamma, beta=beta)
        assert y_np.shape == (b_dim, l_dim, c_dim)
        assert m_np.shape == (b_dim, c_dim)
        assert s_np.shape == (b_dim, c_dim)
        assert y_np.dtype == np.float32
        assert m_np.dtype == np.float32
        assert s_np.dtype == np.float32
        if b_dim * l_dim * c_dim <= 65536:
            y_sc, m_sc, s_sc = rn_ref_scalar_two_pass(x, eps=eps, affine=affine, gamma=gamma, beta=beta)
            np.testing.assert_allclose(y_np, y_sc, rtol=1e-4, atol=1e-4, equal_nan=True)
            np.testing.assert_allclose(m_np, m_sc, rtol=1e-4, atol=1e-4, equal_nan=True)
            np.testing.assert_allclose(s_np, s_sc, rtol=1e-4, atol=1e-4, equal_nan=True)


def test_revin_norm_hand_values_and_roundtrip():
    x, gamma, beta, eps, affine = rn_build_case(RN_CASES[0])
    y, mean_v, std_v = rn_ref_numpy(x, eps=eps, affine=affine, gamma=gamma, beta=beta)
    assert np.isclose(mean_v[0, 0], 2.0, atol=1e-6)
    assert np.isclose(std_v[0, 0], 1.0, atol=1e-6)
    assert np.isclose(y[0, 0, 0], -1.0 / (1.0 + eps), atol=1e-5)
    assert np.isclose(y[0, 1, 0], 1.0 / (1.0 + eps), atol=1e-5)

    x6, g6, b6, eps6, aff6 = rn_build_case(RN_CASES[5])
    y6, m6, s6 = rn_ref_numpy(x6, eps=eps6, affine=aff6, gamma=g6, beta=b6)
    restored = y6 * (s6[:, None, :] + eps6) + m6[:, None, :]
    np.testing.assert_allclose(restored, x6, rtol=1e-4, atol=1e-4)


def test_revin_norm_edge_semantics():
    x_const, g_c, b_c, eps, _ = rn_build_case(RN_CASES[2])
    y_c, m_c, s_c = rn_ref_numpy(x_const, eps=eps, affine=False, gamma=g_c, beta=b_c)
    np.testing.assert_allclose(m_c, 2.0, atol=1e-6)
    np.testing.assert_allclose(s_c, 0.0, atol=1e-6)
    np.testing.assert_allclose(y_c, 0.0, atol=1e-6)

    x_nan_ch, g_n, b_n, eps_n, _ = rn_build_case(RN_CASES[7])
    y_n, m_n, s_n = rn_ref_numpy(x_nan_ch, eps=eps_n, affine=False, gamma=g_n, beta=b_n)
    assert np.all(np.isnan(m_n[:, 0]))
    assert np.all(np.isnan(s_n[:, 0]))
    assert np.all(np.isnan(y_n[:, :, 0]))
    assert np.all(np.isfinite(m_n[:, 1]))

    x_len1 = np.array([[[5.0, np.nan]], [[7.0, 9.0]]], dtype=np.float32)
    gamma = np.array([3.0, 4.0], dtype=np.float32)
    beta = np.array([1.5, -2.5], dtype=np.float32)
    y_l1, m_l1, s_l1 = rn_ref_numpy(x_len1, eps=1e-5, affine=True, gamma=gamma, beta=beta)
    assert np.isclose(m_l1[0, 0], 5.0)
    assert np.isnan(m_l1[0, 1])
    assert np.isclose(s_l1[0, 0], 0.0)
    assert np.isnan(s_l1[0, 1])
    assert np.isclose(y_l1[0, 0, 0], 1.5)
    assert np.isnan(y_l1[0, 0, 1])
    assert np.isclose(y_l1[1, 0, 1], -2.5)


def test_revin_norm_route_coverage():
    expected = {
        "01": "tiny_s23",
        "02": "batch_c4_fused",
        "03": "tiny_s23",
        "04": "tiny_s23",
        "05": "tiny_s23",
        "06": "small_c2",
        "07": "small_pack",
        "08": "small_c2",
        "09": "short_l3c2",
        "10": "c1_rows512",
        "11": "longL_c64",
        "12": "small_c2",
        "13": "small_c2",
        "14": "len1",
        "15": "small_pack",
    }
    for case in RN_CASES:
        pr = case.get("params", {})
        cid = case.get("id", "")
        got = rn_select_route_py(
            pr.get("B", 0), pr.get("L", 0), pr.get("C", 0), 1e-5, pr.get("affine", False), avail=40
        )
        exp_route = expected.get(cid)
        assert got == exp_route, (cid, got, exp_route)
    assert rn_select_route_py(3, 1024, 17, 1e-5, True, avail=40) == "general"
    assert rn_select_route_py(2, 16, 2, 0.0, False, avail=40) == "general"


if __name__ == "__main__":
    test_revin_norm_all_cases()
    test_revin_norm_hand_values_and_roundtrip()
    test_revin_norm_edge_semantics()
    test_revin_norm_route_coverage()
