/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * gaff2_force.h
 *
 * GAFF2 Force Field — Ascend C Kernel (AIV)
 *
 * Computes all GAFF2 bonded (harmonic bond, harmonic angle, Fourier dihedral)
 * and nonbonded (LJ-12-6 + Coulomb) forces and energies on a single NPU tile.
 *
 * Mathematical formulas (GROMACS-consistent):
 *
 * Bond (harmonic):     E_b = Σ ½ k_b * (r - r₀)²
 *   Force on i,j:      F_i = k_b*(r - r₀) * (r_i - r_j)/r  (equal-and-opposite)
 *
 * Angle (harmonic):    E_a = Σ ½ k_θ * (θ - θ₀)²
 *   θ computed from cos(θ) = (r_ji · r_jk) / (|r_ji| * |r_jk|)
 *   Force via chain rule through cos(θ):
 *     dE/dcos = -k_θ*(θ - θ₀) / sin(θ)
 *     F_i = dE/dcos * (cos*e_ji - e_jk) / |r_ji|
 *     F_k = dE/dcos * (cos*e_jk - e_ji) / |r_jk|
 *     F_j = -(F_i + F_k)
 *
 * Dihedral (Fourier):  E_d = Σ Σ (Vₙ/2) * [1 + cos(n·φ - φ₀ₙ)]
 *   dE/dφ = Σ -(Vₙ·n/2) * sin(n·φ - φ₀ₙ)
 *   Force via chain rule through cos(φ) and sin(φ)
 *
 * LJ-12-6:             E_lj = Σ 4ε[(σ/r)¹² - (σ/r)⁶]
 *   Force: F = 24ε/r * [2(σ/r)¹² - (σ/r)⁶]
 *
 * Coulomb:             E_c = Σ q_i*q_j / (4πε₀*r)
 *   Force: F = q_i*q_j / (4πε₀*r²)
 *
 * All forces carry sign: F = -dE/dr (toward lower energy)
 * All energies in kJ/mol, distances in nm.
 */

#ifndef GAFF2_FORCE_H
#define GAFF2_FORCE_H

#ifdef GAFF2_DEVICE
#include "kernel_operator.h"
#include "gaff2_types.h"
#include "gaff2_bonded.h"
using namespace AscendC;
#endif

// ============================================================
// GAFF2 Kernel Class
// ============================================================

class GAFF2ForceKernel {
public:
    __aicore__ GAFF2ForceKernel() {}
    __aicore__ ~GAFF2ForceKernel() {}

    // ============================================================
    // ENTRY POINT: Process all interactions for a tile of atoms
    // ============================================================
    __aicore__ void Process(
        GAFF2Config config,
        GAFF2KernelGM gm,
        int32_t tile_start,
        int32_t tile_end)
    {
        // Get GM pointers — decode uint64_t address to __gm__ typed pointers
        // The safest way: use a pointer-to-__gm__ address as an integer,
        // then convert via memcpy. bisheng supports __builtin_memcpy.
        __gm__ float* coords;
        __gm__ int32_t* types;
        __gm__ int32_t* bonds;
        __gm__ int32_t* angles;
        __gm__ int32_t* dihedrals;
        __gm__ float* type_params;
        __gm__ float* bond_params;
        __gm__ float* angle_params;
        __gm__ float* dihedral_params;
        __gm__ float* forces;
        __gm__ float* pot;
        __gm__ float* virial;
        __gm__ int32_t* exclusion;

        // Use memcpy to bit-copy uint64_t values into __gm__ typed pointers
        constexpr auto gm_address_bytes = sizeof(uint64_t);
        static_assert(sizeof(decltype(coords)) == gm_address_bytes && sizeof(decltype(types)) == gm_address_bytes,
                      "GM pointers use the 64-bit launch ABI");
        __builtin_memcpy(&coords, &gm.coords_gm, gm_address_bytes);
        __builtin_memcpy(&types, &gm.types_gm, gm_address_bytes);
        __builtin_memcpy(&bonds, &gm.bonds_gm, gm_address_bytes);
        __builtin_memcpy(&angles, &gm.angles_gm, gm_address_bytes);
        __builtin_memcpy(&dihedrals, &gm.dihedrals_gm, gm_address_bytes);
        __builtin_memcpy(&type_params, &gm.type_params_gm, gm_address_bytes);
        __builtin_memcpy(&bond_params, &gm.bond_params_gm, gm_address_bytes);
        __builtin_memcpy(&angle_params, &gm.angle_params_gm, gm_address_bytes);
        __builtin_memcpy(&dihedral_params, &gm.dihedral_params_gm, gm_address_bytes);
        __builtin_memcpy(&exclusion, &gm.exclusion_gm, gm_address_bytes);
        __builtin_memcpy(&forces, &gm.forces_gm, gm_address_bytes);
        __builtin_memcpy(&pot, &gm.pot_gm, gm_address_bytes);
        __builtin_memcpy(&virial, &gm.virial_gm, gm_address_bytes);

        ClearOutputs(config.n_atoms, forces, pot, virial);

        // ============================================================
        // 1. BOND STRETCHING — Harmonic E = k(r - r₀)²
        // ============================================================
        gaff2_detail::compute_bonds(config, coords, bonds, bond_params, forces, pot, virial);

        // ============================================================
        // 2. ANGLE BENDING — Harmonic E = k(θ - θ₀)²
        // ============================================================
        gaff2_detail::compute_angles(config, coords, angles, angle_params, forces, pot, virial);

        // ============================================================
        // 3. DIHEDRAL TORSIONS — Fourier E = Σ(Vₙ/2)[1 + cos(nφ - φ₀)]
        // ============================================================
        gaff2_detail::compute_dihedrals(config, coords, dihedrals, dihedral_params, forces, pot, virial);

        // ============================================================
        // 4. NONBONDED INTERACTIONS — LJ-12-6 + Coulomb
        // (Full O(N²) for single-tile; optimized with neighbor lists in Phase 3)
        // ============================================================
        compute_nonbonded(config, coords, types, type_params, exclusion, forces, pot, virial);
    }

private:
    __aicore__ static void ClearOutputs(int32_t n_atoms, __gm__ float* forces, __gm__ float* pot,
                                        __gm__ float* virial) {
        // Clear forces and potentials
        for (int32_t i = 0; i < n_atoms; i++) {
            forces[i * 3 + 0] = 0.0f;
            forces[i * 3 + 1] = 0.0f;
            forces[i * 3 + 2] = 0.0f;
        }
        pot[0] = 0.0f;  // total
        pot[1] = 0.0f;  // bond
        pot[2] = 0.0f;  // angle
        pot[3] = 0.0f;  // dihedral
        pot[4] = 0.0f;  // nonbonded
        virial[0] = 0.0f; virial[1] = 0.0f; virial[2] = 0.0f;
        virial[3] = 0.0f; virial[4] = 0.0f; virial[5] = 0.0f;
    }

    __aicore__ static void EvaluateCoulomb(const GAFF2Config& config, float qi, float qj, float r, float inv_r,
                                            float& e_coul, float& f_coul_mag) {
        constexpr float COULOMB_C = 138.935458f;
        const float inv_r2 = inv_r * inv_r;
        if (config.nb_type == LJ_PME) {
            // PME Ewald short-range: erfc(αr)/r
            float alpha = config.ewald_alpha;
            float x = alpha * r;
            float erfcr = gaff2_erfcf(x);
            float exp_neg_x2 = gaff2_expf_neg(x * x);

            // Energy: q_i*q_j * erfc(αr) / r
            e_coul = COULOMB_C * qi * qj * erfcr * inv_r;

            // Force: q_i*q_j * [erfc(αr)/r² + 2α/√π * exp(-α²r²) / r]
            const float TWO_OVER_SQRT_PI = 1.1283791670955126f;  // 2/√π
            float d_erfc_dr = alpha * TWO_OVER_SQRT_PI * exp_neg_x2 * inv_r;
            f_coul_mag = -COULOMB_C * qi * qj * (erfcr * inv_r2 + d_erfc_dr);
        } else {
            // Plain 1/r Coulomb with cutoff
            e_coul = COULOMB_C * qi * qj * inv_r;
            f_coul_mag = -COULOMB_C * qi * qj * inv_r2;  // negative = repulsive for like charges
        }
    }

    __aicore__ static void EvaluatePair(const GAFF2Config& config, const __gm__ float* type_params,
                                        int32_t tj, float sig_i, float eps_i, float qi, float r2, int32_t excl,
                                        float& e_pair, float& f_pair_mag, float& inv_r) {
        float r = gaff2_sqrtf(r2);
        inv_r = gaff2_recipf(r);

        // ============================================================
        // LJ-12-6
        // ============================================================
        float sig_j = type_params[tj * 3 + 0];
        float eps_j = type_params[tj * 3 + 1];

        // Lorentz-Berthelot combination rules (GROMACS: geometric mean for both)
        float sig_ij = gaff2_sqrtf(sig_i * sig_j);
        float eps_ij = gaff2_sqrtf(eps_i * eps_j);

        // (σ/r)⁶ and (σ/r)¹²
        float sr  = sig_ij * inv_r;
        float sr6 = sr * sr * sr;
        sr6 *= sr6;  // (σ/r)⁶
        float sr12 = sr6 * sr6;  // (σ/r)¹²

        // Energy: 4ε[(σ/r)¹² - (σ/r)⁶]
        float e_lj = 4.0f * eps_ij * (sr12 - sr6);

        // Force magnitude: 24ε/r * [2(σ/r)¹² - (σ/r)⁶]
        float f_lj_mag = 24.0f * eps_ij * inv_r * (2.0f * sr12 - sr6);

        // ============================================================
        // Coulomb (PME Ewald short-range or plain 1/r)
        // ============================================================
        float qj = type_params[tj * 3 + 2];
        float e_coul;
        float f_coul_mag;

        EvaluateCoulomb(config, qi, qj, r, inv_r, e_coul, f_coul_mag);

        // ============================================================
        // Total for this pair (with 1-4 scaling if applicable)
        // ============================================================
        e_pair = e_lj + e_coul;
        f_pair_mag = f_lj_mag + f_coul_mag;

        // Apply 1-4 scaling if this is a 1-4 dihedral pair
        if (excl == 1) {
            e_pair  = e_lj * config.lj_14_scale + e_coul * config.coul_14_scale;
            f_pair_mag = f_lj_mag * config.lj_14_scale + f_coul_mag * config.coul_14_scale;
        }
    }

    __aicore__ void compute_nonbonded(
        GAFF2Config& config,
        __gm__ float* coords,
        __gm__ int32_t* types,
        __gm__ float* type_params,
        __gm__ int32_t* exclusion,
        __gm__ float* forces,
        __gm__ float* pot,
        __gm__ float* virial)
    {
        int32_t n_atoms = config.n_atoms;
        float box_size   = config.box_size;
        float half_box   = config.half_box;
        float cutoff_sq  = config.cutoff_sq;


        float e_nb_total = 0.0f;

        for (int32_t i = 0; i < n_atoms; i++) {
            float xi = coords[i * 3 + 0];
            float yi = coords[i * 3 + 1];
            float zi = coords[i * 3 + 2];
            int32_t ti = types[i];

            // Atom type parameters for atom i: [sigma, epsilon, charge]
            float sig_i = type_params[ti * 3 + 0];
            float eps_i = type_params[ti * 3 + 1];
            float qi    = type_params[ti * 3 + 2];

            for (int32_t j = i + 1; j < n_atoms; j++) {
                // PBC displacement
                float xj = coords[j * 3 + 0];
                float yj = coords[j * 3 + 1];
                float zj = coords[j * 3 + 2];

                float dx = xi - xj;
                float dy = yi - yj;
                float dz = zi - zj;

                // Minimum image convention
                if (dx > half_box)  dx -= box_size;
                if (dx < -half_box) dx += box_size;
                if (dy > half_box)  dy -= box_size;
                if (dy < -half_box) dy += box_size;
                if (dz > half_box)  dz -= box_size;
                if (dz < -half_box) dz += box_size;

                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1e-20f || r2 >= cutoff_sq) continue;

                // ============================================================
                // Exclusion check: 1-2 and 1-3 pairs are fully excluded
                // 1-4 pairs get scaled interaction
                // ============================================================
                int32_t excl = exclusion[i * n_atoms + j];
                if (excl == 2) continue;  // 1-2 or 1-3, fully excluded

                float e_pair, f_pair_mag, inv_r;
                EvaluatePair(config, type_params, types[j], sig_i, eps_i, qi, r2, excl, e_pair, f_pair_mag, inv_r);

                // Force vector: F_i = f_pair_mag * unit_ji (pointing from j to i)
                float fx = f_pair_mag * dx * inv_r;
                float fy = f_pair_mag * dy * inv_r;
                float fz = f_pair_mag * dz * inv_r;

                gaff2_detail::AddPairForceAndVirial(forces, virial, i, j, {dx, dy, dz}, {fx, fy, fz});

                e_nb_total += e_pair;
            }
        }

        pot[4] = e_nb_total;
        pot[0] += e_nb_total;
    }
};

#endif // GAFF2_FORCE_H
