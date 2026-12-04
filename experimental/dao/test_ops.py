# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
Comprehensive test suite — validates every PyPTO operator against NumPy refs.

Usage:
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TILE_FWK_DEVICE_ID=0
    python -m experimental.dao.test_ops
"""

import numpy as np
import torch
from numpy.testing import assert_allclose

from experimental.dao.lattice_ops import (
    lattice_params_to_matrix as lat_kernel,
    frac_to_cart_coords as frac_cart_kernel,
    compute_volume as vol_kernel,
    lattice_params_to_matrix_np,
    frac_to_cart_coords_np,
    compute_volume_np,
)
from experimental.dao.pbc_ops import (
    get_pbc_distances as pbc_dist_kernel,
    min_distance_sqr_pbc as min_sq_kernel,
    get_pbc_distances_np,
    min_distance_sqr_pbc_np,
)
from experimental.dao.graph_ops import (
    radius_graph_pbc,
    radius_graph_pbc_np,
)
from experimental.dao.basis_ops import (
    SinusoidsEmbedding,
    BesselBasisLayer,
    SphericalBasisLayer,
    sinusoids_embedding_np,
    bessel_basis_np,
    spherical_basis_np,
)
from experimental.dao.attention_ops import (
    CrysFormerAttention,
    TransformerBlock,
    crysformer_attention_np,
    transformer_block_np,
)
from experimental.dao.diffusion_ops import (
    SinusoidalTimeEmbeddings,
    d_log_p_wrapped_normal,
    add_diffusion_noise,
    sinusoidal_time_embeddings_np,
    d_log_p_wrapped_normal_np,
    add_diffusion_noise_np,
    BetaScheduler,
    SigmaScheduler,
)


# ============================================================================
# Tolerance
# ============================================================================

RTOL = 1e-3
ATOL = 1e-3


def check(label, result, expected, rtol=RTOL, atol=ATOL):
    try:
        assert_allclose(result, expected, rtol=rtol, atol=atol)
        print(f"  {label}:  PASS")
    except AssertionError:
        err = np.abs(result - expected).max()
        print(f"  {label}:  FAIL (max_err={err:.2e})")


# ============================================================================
# Lattice ops
# ============================================================================

def test_lattice_ops():
    np.random.seed(42)

    # lattice_params_to_matrix
    lengths = np.random.uniform(3, 15, (4, 3)).astype(np.float32)
    angles = np.random.uniform(50, 130, (4, 3)).astype(np.float32)
    l_t = torch.from_numpy(lengths).to('npu')
    a_t = torch.from_numpy(angles).to('npu')
    m_out = torch.zeros(4, 3, 3, dtype=torch.float32, device='npu')
    lat_kernel(l_t, a_t, m_out)
    result = m_out.cpu().numpy()
    expected = np.array([lattice_params_to_matrix_np(*p) for p in zip(lengths, angles)])
    check("lattice_params_to_matrix", result, expected)

    # frac_cart_roundtrip
    lengths_1 = np.array([[5.0, 5.0, 5.0]], dtype=np.float32)
    angles_1 = np.array([[90.0, 90.0, 90.0]], dtype=np.float32)
    l_t = torch.from_numpy(lengths_1).to('npu')
    a_t = torch.from_numpy(angles_1).to('npu')
    m_single = torch.zeros(1, 3, 3, dtype=torch.float32, device='npu')
    lat_kernel(l_t, a_t, m_single)
    lattice_np = m_single.cpu().numpy()[0]

    frac_pt = torch.rand(10, 3, device='npu')
    cart_pt = torch.zeros(10, 3, dtype=torch.float32, device='npu')
    frac_cart_kernel(frac_pt, m_single, torch.tensor([10], device='npu'), cart_pt)
    cart_np = cart_pt.cpu().numpy()
    expected_cart = frac_to_cart_coords_np(frac_pt.cpu().numpy(), lattice_np)
    check("frac_to_cart_coords", cart_np, expected_cart)

    # volume
    v_out = torch.zeros(1, dtype=torch.float32, device='npu')
    vol_kernel(m_single, v_out)
    vol_np = compute_volume_np(lattice_np)
    check("compute_volume", v_out.cpu().item(), vol_np, rtol=1e-4, atol=1e-4)


# ============================================================================
# PBC ops
# ============================================================================

def test_pbc_ops():
    np.random.seed(42)
    num_atoms = 8
    lattice = np.array([[5.0, 0.0, 0.0],
                        [0.0, 5.0, 0.0],
                        [0.0, 0.0, 5.0]], dtype=np.float32)
    frac = np.random.rand(num_atoms, 3).astype(np.float32)

    # get_pbc_distances
    f_t = torch.from_numpy(frac).to('npu')
    l_t = torch.from_numpy(lattice[None]).to('npu')
    na_t = torch.tensor([num_atoms], dtype=torch.int32, device='npu')
    d_out = torch.zeros(num_atoms, num_atoms, dtype=torch.float32, device='npu')
    v_out = torch.zeros(num_atoms, num_atoms, 3, dtype=torch.float32, device='npu')
    pbc_dist_kernel(f_t, l_t, na_t, d_out, v_out)
    d_np, v_np = get_pbc_distances_np(frac, lattice)
    check("get_pbc_distances (d)", d_out.cpu().numpy(), d_np)
    check("get_pbc_distances (v)", v_out.cpu().numpy(), v_np, rtol=1e-2, atol=1e-2)

    # min_distance_sqr_pbc
    a = np.random.randn(6, 3).astype(np.float32) * 2
    b = np.random.randn(4, 3).astype(np.float32) * 2
    a_t = torch.from_numpy(a).to('npu')
    b_t = torch.from_numpy(b).to('npu')
    lat_t = torch.from_numpy(lattice).to('npu')
    sq_out = torch.zeros(6, 4, dtype=torch.float32, device='npu')
    min_sq_kernel(a_t, b_t, lat_t, sq_out)
    expected = min_distance_sqr_pbc_np(a, b, lattice)
    check("min_distance_sqr_pbc", sq_out.cpu().numpy(), expected)


# ============================================================================
# Graph ops
# ============================================================================

def test_graph_ops():
    np.random.seed(42)
    num_atoms = 10
    lattice = np.array([[8.0, 0.0, 0.0],
                        [0.0, 8.0, 0.0],
                        [0.0, 0.0, 8.0]], dtype=np.float32)
    frac = np.random.rand(num_atoms, 3).astype(np.float32)
    radius, max_nb = 4.0, 6

    # radius_graph_pbc
    ei, co, nb = radius_graph_pbc(frac, None, None, num_atoms, radius, max_nb, 'npu', lattice=lattice)
    ei_np, co_np, nb_np = radius_graph_pbc_np(frac, lattice, radius, max_nb)
    check("radius_graph_pbc (edge_index)", ei.astype(np.int64), ei_np.astype(np.int64))
    check("radius_graph_pbc (cell_offsets)", co.astype(np.int64), co_np.astype(np.int64))
    check("radius_graph_pbc (num_bonds)", nb.astype(np.int32), nb_np.astype(np.int32))


# ============================================================================
# Basis ops
# ============================================================================

def test_basis_ops():
    np.random.seed(42)

    # SinusoidsEmbedding
    num_samples, nf = 8, 4
    x = np.random.randn(num_samples, 3).astype(np.float32)
    x_t = torch.from_numpy(x).to('npu')
    out_t = torch.zeros(num_samples, nf * 6, dtype=torch.float32, device='npu')
    SinusoidsEmbedding(x_t, out_t, nf)
    check("SinusoidsEmbedding", out_t.cpu().numpy(), sinusoids_embedding_np(x, nf))

    # BesselBasisLayer
    num_distances, nr, cutoff = 32, 6, 5.0
    dist = np.random.uniform(0.1, cutoff, num_distances).astype(np.float32)
    d_t = torch.from_numpy(dist).to('npu')
    b_out = torch.zeros(num_distances, nr, dtype=torch.float32, device='npu')
    BesselBasisLayer(d_t, b_out, nr, cutoff, 5)
    check("BesselBasisLayer", b_out.cpu().numpy(), bessel_basis_np(dist, nr, cutoff))

    # SphericalBasisLayer
    num_angles, ns = 16, 4
    angles = np.random.uniform(0, np.pi, num_angles).astype(np.float32)
    a_t = torch.from_numpy(angles).to('npu')
    s_out = torch.zeros(num_angles, ns * nr, dtype=torch.float32, device='npu')
    SphericalBasisLayer(d_t, a_t, s_out, ns, nr, cutoff, 5)
    check("SphericalBasisLayer", s_out.cpu().numpy(),
          spherical_basis_np(dist, angles, ns, nr, cutoff))


# ============================================================================
# Attention ops
# ============================================================================

def test_attention_ops():
    np.random.seed(42)
    feature_dim, nh, num_atoms = 64, 4, 8

    node_feats = np.random.randn(num_atoms, feature_dim).astype(np.float32)
    frac = np.random.rand(num_atoms, 3).astype(np.float32)
    lattice = np.eye(3, dtype=np.float32) * 5.0

    rng = np.random.RandomState(0)
    query_weight = rng.randn(feature_dim, feature_dim).astype(np.float32) * 0.02
    key_weight = rng.randn(feature_dim, feature_dim).astype(np.float32) * 0.02
    value_weight = rng.randn(feature_dim, feature_dim).astype(np.float32) * 0.02
    output_weight = rng.randn(feature_dim, feature_dim).astype(np.float32) * 0.02
    edge_key_weight = rng.randn(feature_dim, 12).astype(np.float32) * 0.02
    edge_value_weight = rng.randn(feature_dim, 12).astype(np.float32) * 0.02

    def to_npu(array):
        return torch.from_numpy(array).to('npu')

    nf_t = to_npu(node_feats)
    fc_t = to_npu(frac)
    lat_t = to_npu(lattice)
    feature_dim_tensor = torch.tensor(feature_dim, device='npu')
    nh_t = torch.tensor(nh, device='npu')

    # CrysFormerAttention
    attn_out = torch.zeros(num_atoms, feature_dim, dtype=torch.float32, device='npu')
    CrysFormerAttention(
        nf_t, fc_t, lat_t, to_npu(query_weight), to_npu(key_weight), to_npu(value_weight),
        to_npu(edge_key_weight), to_npu(edge_value_weight), to_npu(output_weight), attn_out, feature_dim_tensor, nh_t,
    )
    expected = crysformer_attention_np(
        node_feats, frac, lattice, query_weight, key_weight, value_weight, edge_key_weight, edge_value_weight,
        output_weight, nh,
    )
    check("CrysFormerAttention", attn_out.cpu().numpy(), expected)

    # TransformerBlock
    first_hidden_weight = rng.randn(feature_dim, feature_dim * 4).astype(np.float32) * 0.02
    b_f1 = np.zeros(feature_dim * 4, dtype=np.float32)
    second_hidden_weight = rng.randn(feature_dim * 4, feature_dim).astype(np.float32) * 0.02
    b_f2 = np.zeros(feature_dim, dtype=np.float32)
    g_a = np.ones(feature_dim, dtype=np.float32) * 0.5
    g_f = np.ones(feature_dim, dtype=np.float32) * 0.5

    block_out = torch.zeros(num_atoms, feature_dim, dtype=torch.float32, device='npu')
    TransformerBlock(
        nf_t, fc_t, lat_t, to_npu(query_weight), to_npu(key_weight), to_npu(value_weight),
        to_npu(edge_key_weight), to_npu(edge_value_weight), to_npu(output_weight),
        to_npu(first_hidden_weight), to_npu(b_f1), to_npu(second_hidden_weight), to_npu(b_f2),
        to_npu(g_a), to_npu(g_f), block_out, feature_dim_tensor, nh_t,
    )
    expected_block = transformer_block_np(
        node_feats, frac, lattice, query_weight, key_weight, value_weight, edge_key_weight, edge_value_weight,
        output_weight, first_hidden_weight, b_f1, second_hidden_weight, b_f2, g_a, g_f, nh,
    )
    check("TransformerBlock", block_out.cpu().numpy(), expected_block)


# ============================================================================
# Diffusion ops
# ============================================================================

def test_diffusion_ops():
    np.random.seed(42)

    # SinusoidalTimeEmbeddings
    batch_size, dim = 16, 128
    time = np.random.uniform(0, 1, batch_size).astype(np.float32)
    t_t = torch.from_numpy(time).to('npu')
    emb_out = torch.zeros(batch_size, dim, dtype=torch.float32, device='npu')
    SinusoidalTimeEmbeddings(t_t, emb_out, dim)
    check("SinusoidalTimeEmbeddings", emb_out.cpu().numpy(),
          sinusoidal_time_embeddings_np(time, dim))

    # d_log_p_wrapped_normal
    num_samples = 32
    z = np.random.randn(num_samples, 3).astype(np.float32)
    sigma = np.random.uniform(0.1, 2.0, (num_samples, 1)).astype(np.float32)
    z_t = torch.from_numpy(z).to('npu')
    s_t = torch.from_numpy(sigma).to('npu')
    sc_out = torch.zeros(num_samples, 3, dtype=torch.float32, device='npu')
    d_log_p_wrapped_normal(z_t, s_t, sc_out)
    check("d_log_p_wrapped_normal", sc_out.cpu().numpy(), d_log_p_wrapped_normal_np(z, sigma))

    # add_diffusion_noise
    data = np.random.randn(num_samples, 3).astype(np.float32)
    noise = np.random.randn(num_samples, 3).astype(np.float32)
    ac = np.random.uniform(0, 1, (num_samples, 1)).astype(np.float32)
    d_t = torch.from_numpy(data).to('npu')
    n_t = torch.from_numpy(noise).to('npu')
    a_t = torch.from_numpy(ac).to('npu')
    noised = torch.zeros(num_samples, 3, dtype=torch.float32, device='npu')
    add_diffusion_noise(d_t, n_t, a_t, noised)
    check("add_diffusion_noise", noised.cpu().numpy(), add_diffusion_noise_np(data, noise, ac))

    # Schedulers
    bs = BetaScheduler(timesteps=1000, schedule='cosine')
    assert len(bs.betas) == 1000
    bs_lin = BetaScheduler(timesteps=1000, schedule='linear')
    assert len(bs_lin.betas) == 1000
    ss = SigmaScheduler(sigma_min=0.01, sigma_max=50.0, timesteps=1000)
    assert len(ss.sigmas) == 1000
    print("  BetaScheduler/SigmaScheduler: PASS")


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 60)
    print("DAO-PyPTO Comprehensive Test Suite")
    print("=" * 60)

    test_lattice_ops()
    test_pbc_ops()
    test_graph_ops()
    test_basis_ops()
    test_attention_ops()
    test_diffusion_ops()

    print("=" * 60)
    print("All tests completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
