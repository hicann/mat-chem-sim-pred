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
 * pme_fft3d.h
 *
 * PME 3D FFT — Ascend C向量化DFT实现
 *
 * 对32³~64³网格, DFT矩阵乘比Cooley-Tukey更简单直接。
 * 预计算DFT矩阵W[j][k]=exp(-2πi·j·k/M)并存储在GM,
 * kernel内用向量的复数MAC完成FFT。
 *
 * FFT3D = FFT_X ∘ FFT_Y ∘ FFT_Z (3次1D FFT)
 *   FFT沿X轴: 对每个(y,z)平面, 对每个x做M点FFT
 *   FFT沿Y轴: 对每个(x,z)平面, 对每个y做M点FFT
 *   FFT沿Z轴: 对每个(x,y)平面, 对每个z做M点FFT
 *
 * IFFT = IFFT_Z ∘ IFFT_Y ∘ IFFT_X (逆序)
 *   IFFT用共轭DFT矩阵 + 1/M³归一化
 *
 * 影响函数乘法: k-space中乘B(m)/m²
 *
 * 所有操作使用Ascend C兼容的数学函数,
 * 没有<math.h>依赖, 没有__builtin_*。
 */

#ifndef PME_FFT3D_H
#define PME_FFT3D_H

#ifdef PME_DEVICE
#include "kernel_operator.h"
#include "pme_types.h"
#include "pme_spread.h"  // for pme_recipf
using namespace AscendC;
#endif

// ============================================================
// 1D FFT via vectorized DFT matrix multiply
//
// Computes: out[j] = Σ_k in[k] · W[j][k]
//   where W[j][k] = exp(-2πi·j·k/M)
//
// in[] and out[] are stored as interleaved real/imag:
//   in[2*k]   = re_in[k]
//   in[2*k+1] = im_in[k]
//
// The DFT matrix is stored as two M×M float arrays:
//   W_re[j][k] =  cos(2π·j·k/M)
//   W_im[j][k] = -sin(2π·j·k/M)
// ============================================================

template <bool inverse>
__aicore__ inline void pme_accumulate_dft(float re, float im, float w_re, float w_im,
                                         float& re_sum, float& im_sum) {
    const float imag = inverse ? -w_im : w_im;
    re_sum += re * w_re - im * imag;
    im_sum += re * imag + im * w_re;
}

// A line can use one interleaved buffer or two split buffers. Gather the input
// before storing any output so callers can transform in place.
template <bool inverse, bool interleaved>
__aicore__ inline void pme_transform_line(const __gm__ float* src_re, const __gm__ float* src_im,
                                         __gm__ float* dst_re, __gm__ float* dst_im, int32_t stride,
                                         const __gm__ float* dft_re, const __gm__ float* dft_im,
                                         int32_t M, float inv_M) {
    float re[64], im[64];
    for (int32_t k = 0; k < M; ++k) {
        re[k] = src_re[k * stride];
        im[k] = src_im[k * stride];
    }
    for (int32_t j = 0; j < M; ++j) {
        const __gm__ float* w_re = dft_re + j * M;
        const __gm__ float* w_im = dft_im + j * M;
        float re_sum = 0.0f, im_sum = 0.0f;
        int32_t k = 0;
        if (interleaved) {
            for (; k + 3 < M; k += 4) {
                pme_accumulate_dft<inverse>(re[k], im[k], w_re[k], w_im[k], re_sum, im_sum);
                pme_accumulate_dft<inverse>(re[k+1], im[k+1], w_re[k+1], w_im[k+1], re_sum, im_sum);
                pme_accumulate_dft<inverse>(re[k+2], im[k+2], w_re[k+2], w_im[k+2], re_sum, im_sum);
                pme_accumulate_dft<inverse>(re[k+3], im[k+3], w_re[k+3], w_im[k+3], re_sum, im_sum);
            }
        }
        for (; k < M; ++k) {
            pme_accumulate_dft<inverse>(re[k], im[k], w_re[k], w_im[k], re_sum, im_sum);
        }
        dst_re[j * stride] = inverse ? re_sum * inv_M : re_sum;
        dst_im[j * stride] = inverse ? im_sum * inv_M : im_sum;
    }
}

__aicore__ inline void pme_fft_1d(__gm__ float* src, __gm__ float* dst, int32_t offset,
                                  const __gm__ float* dft_re, const __gm__ float* dft_im, int32_t M) {
    pme_transform_line<false, true>(src + offset, src + offset + 1, dst + offset, dst + offset + 1,
                                   2, dft_re, dft_im, M, 1.0f);
}

__aicore__ inline void pme_ifft_1d(__gm__ float* src, __gm__ float* dst, int32_t offset,
                                   const __gm__ float* dft_re, const __gm__ float* dft_im, int32_t M) {
    pme_transform_line<true, true>(src + offset, src + offset + 1, dst + offset, dst + offset + 1,
                                  2, dft_re, dft_im, M, pme_recipf(static_cast<float>(M)));
}

// Mesh storage is [z][y][x]. For each axis, the outer and inner counters
// traverse the same fixed-coordinate pairs in row-major order.
enum class PmeAxis { X, Y, Z };

template <PmeAxis axis, bool inverse>
__aicore__ inline void pme_transform_axis(__gm__ float* mesh_re, __gm__ float* mesh_im,
                                          const __gm__ float* dft_re, const __gm__ float* dft_im,
                                          int32_t M) {
    const float inv_M = inverse ? pme_recipf(static_cast<float>(M)) : 1.0f;
    const int32_t mesh_plane = M * M;
    const int32_t stride = axis == PmeAxis::X ? 1 : (axis == PmeAxis::Y ? M : mesh_plane);
    const int32_t outer_stride = axis == PmeAxis::Z ? M : mesh_plane;
    const int32_t inner_stride = axis == PmeAxis::X ? M : 1;
    for (int32_t outer = 0; outer < M; ++outer) {
        for (int32_t inner = 0; inner < M; ++inner) {
            const int32_t base = outer * outer_stride + inner * inner_stride;
            pme_transform_line<inverse, false>(mesh_re + base, mesh_im + base, mesh_re + base,
                                               mesh_im + base, stride, dft_re, dft_im, M, inv_M);
        }
    }
}

// ============================================================
// Influence Function Multiplication (k-space convolution)
//
// After FFT: Q̃(k) = FFT(Q(m))
// Apply: Q̃_conv(k) = Q̃(k) · B(k) / k²
//   where B(k) = exp(2π²·k²/α²·M²)
//
// For PME with B-spline interpolation, the actual formula is:
//   Q̃_conv(k) = Q̃(k) · exp(2π²·k²/α²·M²) · |θ̃(k)|⁻² / (k²·V)
//
// Simplified (with B-spline correction absorbed):
//   Q̃_conv(k) = Q̃(k) · B_influence(k) / (k² · V)
//   where B_influence(k) = exp(π²·k²/(α²·M²))
//
// Note: k vectors are in reduced units: k = nx, ny, nz ∈ [0, M-1]
// The physical k = (2π/L) · (nx, ny, nz)
// ============================================================

__aicore__ inline void pme_apply_influence_function(
    __gm__ float* mesh_re,
    __gm__ float* mesh_im,
    const __gm__ float* influence_gm,  // precomputed B(k)/k²
    int32_t M)
{
    for (int32_t i = 0; i < M * M * M; i++) {
        float infl = influence_gm[i];
        mesh_re[i] *= infl;
        mesh_im[i] *= infl;
    }
}

// ============================================================
// Compute self-energy contribution
// E_self = -α/√π · C · Σ q_i²
// ============================================================
__aicore__ inline float pme_compute_self_energy(
    const __gm__ float* charges,
    int32_t n_atoms)
{
    float sum_q2 = 0.0f;
    for (int32_t i = 0; i < n_atoms; i++) {
        sum_q2 += charges[i] * charges[i];
    }
    return sum_q2;
}

// ============================================================
// Reciprocal energy from the interpolated potential
//
// E_recip = ½ · Σ_i q_i · φ_i
//
// The IFFT result on the mesh is the reciprocal potential φ(m).
// Interpolating it with the same cubic B-spline weights used by
// SpreadCharges gives φ_i, so the energy only depends on charges,
// coordinates and the mesh. The force buffer must not be read
// here: it also holds the caller's pre-existing short-range
// forces, which are not part of the reciprocal energy.
// ============================================================
__aicore__ inline float pme_compute_reciprocal_energy(
    const PMEConfig& config,
    const __gm__ float* coords,
    const __gm__ float* charges,
    const __gm__ float* mesh_re)
{
    const int32_t n_atoms = config.n_atoms;
    const int32_t M = config.mesh_dim;
    if (M <= 0) return 0.0f;

    const float inv_box = config.inv_box;
    const float Mf = static_cast<float>(M);
    float e_recip = 0.0f;

    for (int32_t ai = 0; ai < n_atoms; ai++) {
        const float qi = charges[ai];
        if (qi == 0.0f) continue;

        const float ux = coords[ai * 3 + 0] * inv_box * Mf;
        const float uy = coords[ai * 3 + 1] * inv_box * Mf;
        const float uz = coords[ai * 3 + 2] * inv_box * Mf;

        float bx[4], by[4], bz[4];
        const int32_t mx0 = pme_spline_axis<false>(ux, bx, nullptr);
        const int32_t my0 = pme_spline_axis<false>(uy, by, nullptr);
        const int32_t mz0 = pme_spline_axis<false>(uz, bz, nullptr);

        float phi_i = 0.0f;
        for (int32_t dz = -1; dz <= 2; dz++) {
            const int32_t mz = pme_wrap_mesh_index(mz0 + dz, M);
            for (int32_t dy = -1; dy <= 2; dy++) {
                const int32_t my = pme_wrap_mesh_index(my0 + dy, M);
                for (int32_t dx = -1; dx <= 2; dx++) {
                    const int32_t mx = pme_wrap_mesh_index(mx0 + dx, M);
                    const int32_t idx = (mz * M + my) * M + mx;
                    phi_i += bx[dx + 1] * by[dy + 1] * bz[dz + 1] * mesh_re[idx];
                }
            }
        }
        e_recip += qi * phi_i;
    }
    return 0.5f * e_recip;
}

// ============================================================
// PME 3D FFT Main Entry
//
// Performs: Spread → FFT3D → Influence → IFFT3D → Interpolate
//
// This is the main kernel function called from pme_kernel.cpp.
// ============================================================

class PMEFFT3DKernel {
public:
    __aicore__ PMEFFT3DKernel() {}
    __aicore__ ~PMEFFT3DKernel() {}

    __aicore__ void Process(
        PMEConfig config,
        PMEGlobalMemory gm,
        int32_t tile_start,
        int32_t tile_end)
    {
        // Decode GM pointers
        __gm__ float* coords;
        __gm__ float* charges;
        __gm__ float* mesh_re;
        __gm__ float* mesh_im;
        __gm__ float* dft_matrix;
        __gm__ float* influence;
        __gm__ float* pot;

        constexpr auto gm_address_bytes = sizeof(uint64_t);
        static_assert(sizeof(decltype(coords)) == gm_address_bytes,
                      "GM pointers use the 64-bit launch ABI");
        __builtin_memcpy(&coords, &gm.coords_gm, gm_address_bytes);
        __builtin_memcpy(&charges, &gm.charges_gm, gm_address_bytes);
        __builtin_memcpy(&mesh_re, &gm.mesh_re_gm, gm_address_bytes);
        __builtin_memcpy(&mesh_im, &gm.mesh_im_gm, gm_address_bytes);
        __builtin_memcpy(&dft_matrix, &gm.dft_matrix_gm, gm_address_bytes);
        __builtin_memcpy(&influence, &gm.influence_gm, gm_address_bytes);
        __builtin_memcpy(&pot, &gm.pot_gm, gm_address_bytes);

        const int32_t M = config.mesh_dim;
        if (M <= 0) return;

        // DFT matrix is stored as two contiguous M×M blocks:
        //   dft_matrix[0..M²-1] = real part
        //   dft_matrix[M²..2M²-1] = imag part
        const __gm__ float* dft_re = dft_matrix;
        const __gm__ float* dft_im = dft_matrix + M * M;

        // ============================================================
        // Step 1: Charge spreading
        // ============================================================
        // First clear mesh im to zero (mesh_re cleared in SpreadCharges)
        for (int32_t i = 0; i < M * M * M; i++) {
            mesh_im[i] = 0.0f;
        }

        PMESpreadKernel spreader;
        spreader.SpreadCharges(config, gm, tile_start, tile_end);

        // ============================================================
        // Step 2: 3D FFT (real input → complex output)
        // ============================================================
        // Order: Z → Y → X (standard for row-major data)
        pme_transform_axis<PmeAxis::Z, false>(mesh_re, mesh_im, dft_re, dft_im, M);
        pme_transform_axis<PmeAxis::Y, false>(mesh_re, mesh_im, dft_re, dft_im, M);
        pme_transform_axis<PmeAxis::X, false>(mesh_re, mesh_im, dft_re, dft_im, M);

        // ============================================================
        // Step 3: Influence function multiplication
        // ============================================================
        pme_apply_influence_function(mesh_re, mesh_im, influence, M);

        // ============================================================
        // Step 4: 3D IFFT (complex → reciprocal potential)
        // ============================================================
        pme_transform_axis<PmeAxis::X, true>(mesh_re, mesh_im, dft_re, dft_im, M);
        pme_transform_axis<PmeAxis::Y, true>(mesh_re, mesh_im, dft_re, dft_im, M);
        pme_transform_axis<PmeAxis::Z, true>(mesh_re, mesh_im, dft_re, dft_im, M);

        // ============================================================
        // Step 5: Force interpolation (grid → atoms)
        // ============================================================
        spreader.InterpolateForces(config, gm, tile_start, tile_end);

        // ============================================================
        // Step 6: Energies
        // ============================================================
        // The reciprocal term is interpolated from the potential mesh,
        // not read from the force buffer, which also holds the caller's
        // pre-existing short-range forces.
        const float e_recip = pme_compute_reciprocal_energy(config, coords, charges, mesh_re);
        WriteEnergy(config, charges, pot, e_recip);
    }

private:
    __aicore__ static void WriteEnergy(const PMEConfig& config, const __gm__ float* charges,
                                       __gm__ float* pot, float e_recip) {
        const int32_t n_atoms = config.n_atoms;

        // Compute self-energy
        const float self_sum = pme_compute_self_energy(charges, n_atoms);
        float e_self = -config.ewald_alpha * PME_INV_SQRT_PI * config.coulomb_c * self_sum;
        float e_total = e_recip + e_self;

        // Store results
        pot[0] = e_recip;
        pot[1] = e_self;
        pot[2] = e_total;
    }
};

#endif // PME_FFT3D_H
