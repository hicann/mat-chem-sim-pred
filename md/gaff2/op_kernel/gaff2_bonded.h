/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GAFF2_BONDED_H
#define GAFF2_BONDED_H

#include "gaff2_types.h"
#include "gaff2_math.h"

namespace gaff2_detail {

// Compute the angle geometry before converting its cosine to potential energy.
__aicore__ inline bool GetAngleGeometry(const Vector3& rji, const Vector3& rjk,
                                        float& inv_rji, float& inv_rjk, float& cos_theta) {
    const float rji2 = rji.x * rji.x + rji.y * rji.y + rji.z * rji.z;
    const float rjk2 = rjk.x * rjk.x + rjk.y * rjk.y + rjk.z * rjk.z;
    if (rji2 < 1e-20f || rjk2 < 1e-20f) return false;
    inv_rji = gaff2_rsqrtf(rji2);
    inv_rjk = gaff2_rsqrtf(rjk2);
    cos_theta = (rji.x * rjk.x + rji.y * rjk.y + rji.z * rjk.z) * inv_rji * inv_rjk;
    cos_theta = gaff2_fmaxf(-1.0f, gaff2_fminf(1.0f, cos_theta));
    return true;
}

__aicore__ inline void AddAngleForce(__gm__ float* forces, __gm__ float* virial,
                                     int32_t atom_i, int32_t atom_j, int32_t atom_k,
                                     const Vector3& pi, const Vector3& pj, const Vector3& pk,
                                     const Vector3& rji, const Vector3& rjk, float inv_rji, float inv_rjk,
                                     float cos_theta, float dE_dcos) {
    // Unit vectors
    float uji_x = rji.x * inv_rji, uji_y = rji.y * inv_rji, uji_z = rji.z * inv_rji;
    float ujk_x = rjk.x * inv_rjk, ujk_y = rjk.y * inv_rjk, ujk_z = rjk.z * inv_rjk;

    // Force on atom i: F_i = (dE/dcos) * (cosθ * u_ji - u_jk) / |r_ji|
    float fi_x = dE_dcos * (cos_theta * uji_x - ujk_x) * inv_rji;
    float fi_y = dE_dcos * (cos_theta * uji_y - ujk_y) * inv_rji;
    float fi_z = dE_dcos * (cos_theta * uji_z - ujk_z) * inv_rji;

    // Force on atom k: F_k = (dE/dcos) * (cosθ * u_jk - u_ji) / |r_jk|
    float fk_x = dE_dcos * (cos_theta * ujk_x - uji_x) * inv_rjk;
    float fk_y = dE_dcos * (cos_theta * ujk_y - uji_y) * inv_rjk;
    float fk_z = dE_dcos * (cos_theta * ujk_z - uji_z) * inv_rjk;

    // Force on atom j: F_j = -(F_i + F_k) (Newton's 3rd)
    float fj_x = -(fi_x + fk_x);
    float fj_y = -(fi_y + fk_y);
    float fj_z = -(fi_z + fk_z);

    // Accumulate
    forces[atom_i * 3 + 0] += fi_x; forces[atom_i * 3 + 1] += fi_y; forces[atom_i * 3 + 2] += fi_z;
    forces[atom_j * 3 + 0] += fj_x; forces[atom_j * 3 + 1] += fj_y; forces[atom_j * 3 + 2] += fj_z;
    forces[atom_k * 3 + 0] += fk_x; forces[atom_k * 3 + 1] += fk_y; forces[atom_k * 3 + 2] += fk_z;

    // Virial (pair-wise: -r_ij * F_j for each interacting pair)
    // For angle, treat as 3-body: each pair (ij, jk) contributes
    // W_αβ = Σ -r_ab_α * F_a_β  (sum over all atoms a, reference b)
    // Simplified: W = -r_ji·F_i - r_jk·F_k - r_ji·F_j_partial etc.
    // Actually the correct virial for internal forces is:
    // W = -Σ_i r_i × F_i = -(r_i·F_i + r_j·F_j + r_k·F_k)
    // This gives the volume-scaling response correctly.
    float w_xx = pi.x * fi_x + pj.x * fj_x + pk.x * fk_x;
    float w_yy = pi.y * fi_y + pj.y * fj_y + pk.y * fk_y;
    float w_zz = pi.z * fi_z + pj.z * fj_z + pk.z * fk_z;
    float w_xy = pi.x * fi_y + pj.x * fj_y + pk.x * fk_y;
    float w_xz = pi.x * fi_z + pj.x * fj_z + pk.x * fk_z;
    float w_yz = pi.y * fi_z + pj.y * fj_z + pk.y * fk_z;

    // GROMACS virial convention: W_αβ = -Σ_i r_i_α * F_i_β
    // So we accumulate -w_αβ since our F_i is the actual force on atom i
    virial[0] -= w_xx; virial[1] -= w_yy; virial[2] -= w_zz;
    virial[3] -= w_xy; virial[4] -= w_xz; virial[5] -= w_yz;
}

struct DihedralGeometry {
    Vector3 rba, rbc, n1, n2;
    float n1_sq, n2_sq, cos_phi, sin_phi;
};

// Normals are perpendicular to the two planes sharing the central bond.
__aicore__ inline bool GetDihedralGeometry(const Vector3 (&p)[4], DihedralGeometry& g) {
    g.rba = {p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z};
    g.rbc = {p[1].x - p[2].x, p[1].y - p[2].y, p[1].z - p[2].z};
    const Vector3 rcd{p[3].x - p[2].x, p[3].y - p[2].y, p[3].z - p[2].z};
    gaff2_cross_product(g.rba.x, g.rba.y, g.rba.z, g.rbc.x, g.rbc.y, g.rbc.z, g.n1.x, g.n1.y, g.n1.z);
    gaff2_cross_product(g.rbc.x, g.rbc.y, g.rbc.z, rcd.x, rcd.y, rcd.z, g.n2.x, g.n2.y, g.n2.z);
    g.n1_sq = g.n1.x * g.n1.x + g.n1.y * g.n1.y + g.n1.z * g.n1.z;
    g.n2_sq = g.n2.x * g.n2.x + g.n2.y * g.n2.y + g.n2.z * g.n2.z;
    if (g.n1_sq < 1e-10f || g.n2_sq < 1e-10f) return false;

    const float inv_n1 = gaff2_rsqrtf(g.n1_sq);
    const float inv_n2 = gaff2_rsqrtf(g.n2_sq);
    const float n1_mag = g.n1_sq * inv_n1;
    const float n2_mag = g.n2_sq * inv_n2;
    g.cos_phi = (g.n1.x * g.n2.x + g.n1.y * g.n2.y + g.n1.z * g.n2.z) * inv_n1 * inv_n2;
    g.cos_phi = gaff2_fmaxf(-1.0f, gaff2_fminf(1.0f, g.cos_phi));

    Vector3 cross;
    gaff2_cross_product(g.rba.x, g.rba.y, g.rba.z, rcd.x, rcd.y, rcd.z, cross.x, cross.y, cross.z);
    const float scalar = g.rbc.x * cross.x + g.rbc.y * cross.y + g.rbc.z * cross.z;
    g.sin_phi = scalar * gaff2_recipf(n1_mag * n2_mag);
    g.sin_phi = gaff2_fmaxf(-1.0f, gaff2_fminf(1.0f, g.sin_phi));
    return !(gaff2_fabsf(g.sin_phi) < 1e-10f && gaff2_fabsf(g.cos_phi) < 1e-10f);
}

__aicore__ inline float EvaluateDihedral(const __gm__ float* dihedral_params, int32_t type_idx,
                                         float cos_phi, float sin_phi, float& dE_dphi) {
    // Read dihedral parameters for this type
    // Layout: [Vn_1..6, period_1..6, phase_1..6, n_terms, pad_0, pad_1, pad_2]
    // All floats; period values stored as floats then cast
    constexpr int32_t DIH_PARAM_STRIDE = 22;
    int32_t param_base = type_idx * DIH_PARAM_STRIDE;

    // Read the number of Fourier terms
    int32_t n_terms = (int32_t)dihedral_params[param_base + 18];

    // Compute cos(nφ) and sin(nφ) for n=1..max_period using recurrence
    float cn[7];  // cos(n*phi) for n=0..6
    float sn[7];  // sin(n*phi) for n=0..6
    cn[0] = 1.0f;
    sn[0] = 0.0f;
    cn[1] = cos_phi;
    sn[1] = sin_phi;
    for (int32_t n = 2; n <= 6; n++) {
        // Chebyshev recurrence: cos(nφ) = 2cos(φ)*cos((n-1)φ) - cos((n-2)φ)
        //                       sin(nφ) = 2cos(φ)*sin((n-1)φ) - sin((n-2)φ)
        cn[n] = 2.0f * cos_phi * cn[n-1] - cn[n-2];
        sn[n] = 2.0f * cos_phi * sn[n-1] - sn[n-2];
    }

    // Accumulate energy and force for all Fourier terms
    dE_dphi = 0.0f;
    float e_dih = 0.0f;

    for (int32_t t = 0; t < n_terms && t < 6; t++) {
        float Vn    = dihedral_params[param_base + t];         // Vn[t]
        float period_f = dihedral_params[param_base + 6 + t];  // period[t] as float
        float phase = dihedral_params[param_base + 12 + t];    // phase[t] (radians)
        int32_t n   = (int32_t)period_f;

        // cos(nφ - φ₀) = cos(nφ)*cos(φ₀) + sin(nφ)*sin(φ₀)
        float cos_nphi_m_phi0 = cn[n] * gaff2_cosf(phase) + sn[n] * gaff2_sinf(phase);

        // Energy: (Vn/2) * [1 + cos(nφ - φ₀)]
        e_dih += 0.5f * Vn * (1.0f + cos_nphi_m_phi0);

        // dE/dφ contribution: -(Vn * n / 2) * sin(nφ - φ₀)
        // sin(nφ - φ₀) = sin(nφ)*cos(φ₀) - cos(nφ)*sin(φ₀)
        float sin_nphi_m_phi0 = sn[n] * gaff2_cosf(phase) - cn[n] * gaff2_sinf(phase);
        dE_dphi += -0.5f * Vn * (float)n * sin_nphi_m_phi0;
    }
    return e_dih;
}

__aicore__ inline void ComputeDihedralForces(const DihedralGeometry& geometry, float dE_dphi,
                                             Vector3 (&corrections)[4]) {
    // Preserve the signed scaling order of the original force calculation.
    float inv_n1_sq = gaff2_recipf(geometry.n1_sq);
    float inv_n2_sq = gaff2_recipf(geometry.n2_sq);


    float hn1_x = geometry.n1.x * inv_n1_sq;
    float hn1_y = geometry.n1.y * inv_n1_sq;
    float hn1_z = geometry.n1.z * inv_n1_sq;
    float hn2_x = geometry.n2.x * inv_n2_sq;
    float hn2_y = geometry.n2.y * inv_n2_sq;
    float hn2_z = geometry.n2.z * inv_n2_sq;

    float pref = dE_dphi;

    float fi_x, fi_y, fi_z;
    gaff2_cross_product(geometry.rbc.x, geometry.rbc.y, geometry.rbc.z, hn1_x, hn1_y, hn1_z, fi_x, fi_y, fi_z);
    fi_x = -pref * fi_x;
    fi_y = -pref * fi_y;
    fi_z = -pref * fi_z;

    float fl_x, fl_y, fl_z;
    gaff2_cross_product(geometry.rbc.x, geometry.rbc.y, geometry.rbc.z, hn2_x, hn2_y, hn2_z, fl_x, fl_y, fl_z);
    fl_x = pref * fl_x;
    fl_y = pref * fl_y;
    fl_z = pref * fl_z;




    fi_x = pref * fi_x;  // fi was -pref*(rbc×hn1); correct is +pref*(rbc×hn1)
    fi_y = pref * fi_y;
    fi_z = pref * fi_z;
    fi_x = -fi_x; fi_y = -fi_y; fi_z = -fi_z;

    float fj_x, fj_y, fj_z;
    gaff2_cross_product(geometry.rba.x, geometry.rba.y, geometry.rba.z, hn1_x, hn1_y, hn1_z, fj_x, fj_y, fj_z);
    fj_x = -pref * fj_x;
    fj_y = -pref * fj_y;
    fj_z = -pref * fj_z;

    fl_x = -pref * fl_x;  // fl was pref*(rbc×hn2); correct is -pref*(rbc×hn2)
    fl_y = -pref * fl_y;
    fl_z = -pref * fl_z;
    fl_x = -fl_x; fl_y = -fl_y; fl_z = -fl_z;

    float fk_x = -(fi_x + fj_x + fl_x);
    float fk_y = -(fi_y + fj_y + fl_y);
    float fk_z = -(fi_z + fj_z + fl_z);
    corrections[0] = {fi_x, fi_y, fi_z};
    corrections[1] = {fj_x, fj_y, fj_z};
    corrections[2] = {fk_x, fk_y, fk_z};
    corrections[3] = {fl_x, fl_y, fl_z};
}

__aicore__ inline void AddDihedralForce(__gm__ float* forces, __gm__ float* virial, const int32_t (&atoms)[4],
                                        const Vector3 (&positions)[4], const Vector3 (&corrections)[4]) {
    for (int32_t ai = 0; ai < 4; ++ai) {
        const size_t offset = static_cast<size_t>(atoms[ai]) * 3;
        forces[offset] += corrections[ai].x;
        forces[offset + 1] += corrections[ai].y;
        forces[offset + 2] += corrections[ai].z;
    }
    // Virial: W[α,β] = -Σ r[α] F[β].
    float w_xx = positions[0].x*corrections[0].x + positions[1].x*corrections[1].x + positions[2].x*corrections[2].x + positions[3].x*corrections[3].x;
    float w_yy = positions[0].y*corrections[0].y + positions[1].y*corrections[1].y + positions[2].y*corrections[2].y + positions[3].y*corrections[3].y;
    float w_zz = positions[0].z*corrections[0].z + positions[1].z*corrections[1].z + positions[2].z*corrections[2].z + positions[3].z*corrections[3].z;
    float w_xy = positions[0].x*corrections[0].y + positions[1].x*corrections[1].y + positions[2].x*corrections[2].y + positions[3].x*corrections[3].y;
    float w_xz = positions[0].x*corrections[0].z + positions[1].x*corrections[1].z + positions[2].x*corrections[2].z + positions[3].x*corrections[3].z;
    float w_yz = positions[0].y*corrections[0].z + positions[1].y*corrections[1].z + positions[2].y*corrections[2].z + positions[3].y*corrections[3].z;

    virial[0] -= w_xx; virial[1] -= w_yy; virial[2] -= w_zz;
    virial[3] -= w_xy; virial[4] -= w_xz; virial[5] -= w_yz;
}

__aicore__ inline void compute_bonds(
    GAFF2Config& config,
    __gm__ float* coords,
    __gm__ int32_t* bonds,
    __gm__ float* bond_params,
    __gm__ float* forces,
    __gm__ float* pot,
    __gm__ float* virial)
{
    int32_t n_bonds = config.n_bonds;
    float e_bond_total = 0.0f;

    for (int32_t b = 0; b < n_bonds; b++) {
        int32_t base = b * 6;
        int32_t type_idx = bonds[base + 0] - 1;
        int32_t i = bonds[base + 3] - 1;
        int32_t j = bonds[base + 4] - 1;

        if (i < 0 || j < 0) continue;

        // Get coordinates
        float xi = coords[i * 3 + 0];
        float yi = coords[i * 3 + 1];
        float zi = coords[i * 3 + 2];
        float xj = coords[j * 3 + 0];
        float yj = coords[j * 3 + 1];
        float zj = coords[j * 3 + 2];

        // Displacement (no PBC — bonded atoms are close)
        float dx = xi - xj;
        float dy = yi - yj;
        float dz = zi - zj;
        float r2 = dx * dx + dy * dy + dz * dz;
        float r = gaff2_sqrtf(r2);
        if (r < 1e-10f) continue;

        // Bond parameters: [k, r0, _, _]
        float k     = bond_params[type_idx * 4 + 0];
        float r0    = bond_params[type_idx * 4 + 1];

        // Energy: E = ½ k * (r - r₀)²  (GROMACS harmonic bond convention)
        float dr = r - r0;
        float e_bond = 0.5f * k * dr * dr;
        e_bond_total += e_bond;

        // Force magnitude: F = -dE/dr = -k*(r - r₀)  (derivative of ½k(r-r₀)²)
        // Force on i: F_i = -k*(r - r₀) * (r_i - r_j)/r  (toward j if stretched)
        float f_mag = -k * dr;
        float inv_r = gaff2_recipf(r);
        float fx = f_mag * dx * inv_r;
        float fy = f_mag * dy * inv_r;
        float fz = f_mag * dz * inv_r;

        AddPairForceAndVirial(forces, virial, i, j, {dx, dy, dz}, {fx, fy, fz});
    }

    pot[1] = e_bond_total;
    pot[0] += e_bond_total;
}

__aicore__ inline void compute_angles(
    GAFF2Config& config,
    __gm__ float* coords,
    __gm__ int32_t* angles,
    __gm__ float* angle_params,
    __gm__ float* forces,
    __gm__ float* pot,
    __gm__ float* virial)
{
    int32_t n_angles = config.n_angles;
    float e_angle_total = 0.0f;

    for (int32_t a = 0; a < n_angles; a++) {
        int32_t base = a * 6;
        int32_t type_idx = angles[base + 0] - 1;
        int32_t atom_i = angles[base + 1] - 1;
        int32_t atom_j = angles[base + 2] - 1;
        int32_t atom_k = angles[base + 3] - 1;

        if (atom_i < 0 || atom_j < 0 || atom_k < 0) continue;

        // Coordinates
        float xi = coords[atom_i * 3 + 0], yi = coords[atom_i * 3 + 1], zi = coords[atom_i * 3 + 2];
        float xj = coords[atom_j * 3 + 0], yj = coords[atom_j * 3 + 1], zj = coords[atom_j * 3 + 2];
        float xk = coords[atom_k * 3 + 0], yk = coords[atom_k * 3 + 1], zk = coords[atom_k * 3 + 2];

        // Bond vectors (no PBC for bonded topology)
        float rji_x = xi - xj, rji_y = yi - yj, rji_z = zi - zj;
        float rjk_x = xk - xj, rjk_y = yk - yj, rjk_z = zk - zj;

        float inv_rji, inv_rjk, cos_theta;
        if (!GetAngleGeometry({rji_x, rji_y, rji_z}, {rjk_x, rjk_y, rjk_z},
                              inv_rji, inv_rjk, cos_theta)) continue;

        // θ = acos(cosθ)
        float theta = gaff2_acosf(cos_theta);

        // Angle parameters
        float k_theta  = angle_params[type_idx * 4 + 0];
        float theta0 = angle_params[type_idx * 4 + 1];

        // Energy: E = ½ k * (θ - θ₀)²  (GROMACS harmonic angle convention)
        float dtheta = theta - theta0;
        float e_angle = 0.5f * k_theta * dtheta * dtheta;
        e_angle_total += e_angle;

        // Guard against near-singular sin(θ) ≈ 0
        float sin_theta = gaff2_sqrtf(1.0f - cos_theta * cos_theta);
        if (sin_theta < 1e-10f) continue;

        // dE/dθ = k*(θ - θ₀)  (derivative of ½k(θ-θ₀)²)
        // dE/dcos = dE/dθ * dθ/dcos = -k*(θ - θ₀) / sinθ
        float dE_dcos = -k_theta * dtheta * gaff2_recipf(sin_theta);

        AddAngleForce(forces, virial, atom_i, atom_j, atom_k, {xi, yi, zi}, {xj, yj, zj}, {xk, yk, zk},
                      {rji_x, rji_y, rji_z}, {rjk_x, rjk_y, rjk_z}, inv_rji, inv_rjk, cos_theta, dE_dcos);
    }

    pot[2] = e_angle_total;
    pot[0] += e_angle_total;
}

__aicore__ inline void compute_dihedrals(
    GAFF2Config& config,
    __gm__ float* coords,
    __gm__ int32_t* dihedrals,
    __gm__ float* dihedral_params,
    __gm__ float* forces,
    __gm__ float* pot,
    __gm__ float* virial)
{
    int32_t n_dihedrals = config.n_dihedrals;
    float e_dih_total = 0.0f;
    for (int32_t d = 0; d < n_dihedrals; d++) {
        int32_t base = d * 6;
        int32_t type_idx = dihedrals[base + 0] - 1;
        int32_t i = dihedrals[base + 1] - 1;
        int32_t j = dihedrals[base + 2] - 1;
        int32_t k = dihedrals[base + 3] - 1;
        int32_t l = dihedrals[base + 4] - 1;

        if (i < 0 || j < 0 || k < 0 || l < 0) continue;

        const int32_t atoms[4] = {i, j, k, l};
        Vector3 positions[4];
        for (int32_t ai = 0; ai < 4; ++ai) {
            const size_t offset = static_cast<size_t>(atoms[ai]) * 3;
            positions[ai] = {coords[offset], coords[offset + 1], coords[offset + 2]};
        }
        DihedralGeometry geometry;
        if (!GetDihedralGeometry(positions, geometry)) continue;
        float derivative;
        e_dih_total += EvaluateDihedral(dihedral_params, type_idx, geometry.cos_phi, geometry.sin_phi, derivative);
        if (gaff2_fabsf(derivative) < 1e-15f) continue;
        Vector3 corrections[4];
        ComputeDihedralForces(geometry, derivative, corrections);
        AddDihedralForce(forces, virial, atoms, positions, corrections);
    }

    pot[3] = e_dih_total;
    pot[0] += e_dih_total;
}

} // namespace gaff2_detail

#endif // GAFF2_BONDED_H
