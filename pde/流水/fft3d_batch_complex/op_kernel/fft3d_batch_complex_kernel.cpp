/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT3D_BATCH_COMPLEX_OPP
#include "fft3d_batch_complex_tiling.h"
#endif

#include "fft3d_common.h"
#include "fft3d_c64_a.h"
#include "fft3d_c64_b.h"
#include "fft3d_small_a.h"
#include "fft3d_small_b.h"
#include "fft3d_gen.h"
#include "fft3d_s48_a.h"
#include "fft3d_s48_b.h"
#include "fft3d_s48_c.h"
#include "fft3d_pfa_micro.h"

__aicore__ inline void ls156_line4(__gm__ float* gIn, __gm__ float* gOut, int32_t nB) {
#ifdef __DAV_C220_VEC__
    ls_fft156::MicroUnit::do_line4_fwd(gIn, gOut, nB);
#endif
}

__aicore__ inline void ls156_grid2x2(__gm__ float* gIn, __gm__ float* gOut, int32_t nB) {
#ifdef __DAV_C220_VEC__
    ls_fft156::MicroUnit::do_grid2x2_fwd(gIn, gOut, nB);
#endif
}

__aicore__ inline void ls156_vol4_b(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    if ((nB & 1) == 0) ls_fft156::SmallVolUnit::do_vol4_pair(gIn, gOut, nB, cBits, kNorm);
    else ls_fft156::GeneralUnit::do_vol4_odd_cold(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_pfa1(__gm__ float* gIn, __gm__ float* gOut, int32_t nL, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::Pfa135Unit::do_pfa135<1>(gIn, gOut, nL, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_vol4_s(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::SmallVolUnit::do_vol4_one<true>(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_r46(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::SmallVolUnit::do_rect4x6(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_pl8_s(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::SmallVolUnit::do_plane8<true>(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_vol8_s(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::SmallVolUnit::do_vol8<true>(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_vol8_b(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::SmallVolUnit::do_vol8<false>(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_pfa2(__gm__ float* gIn, __gm__ float* gOut, int32_t nP, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::Pfa135Unit::do_pfa135<2>(gIn, gOut, nP, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_c64(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, int32_t nx, int32_t ny, int32_t nz, uint32_t cBits, float kNorm)
{
#ifdef __DAV_C220_CUBE__
    ls_fft156::Cube64Unit::c64_aic(gIn, gOut, nB, nx, ny, nz);
#endif
#ifdef __DAV_C220_VEC__
    ls_fft156::Cube64Unit::c64_aiv(gIn, gOut, nB, nx, ny, nz, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_s48(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, int32_t nx, int32_t ny, int32_t nz, uint32_t cBits, float kNorm)
{
#ifdef __DAV_C220_CUBE__
    ls_fft156::Slab48Unit::s48_aic(gIn, gOut, nB, nx, ny, nz);
#endif
#ifdef __DAV_C220_VEC__
    ls_fft156::Slab48Unit::s48_aiv(gIn, gOut, nB, nx, ny, nz, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_pl8_b(__gm__ float* gIn, __gm__ float* gOut, int32_t nB, uint32_t cBits, float kNorm) {
#ifdef __DAV_C220_VEC__
    ls_fft156::SmallVolUnit::do_plane8<false>(gIn, gOut, nB, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_micro(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, int32_t lid, uint32_t cBits, float kNorm)
{
#ifdef __DAV_C220_VEC__
    ls_fft156::MicroUnit::do_micro_dft(gIn, gOut, nB, lid, cBits, kNorm);
#endif
}

__aicore__ inline void ls156_gen(
    __gm__ float* gIn, __gm__ float* gOut, int64_t nB, int64_t nx, int64_t ny, int64_t nz, uint32_t cBits, float kNorm)
{
    ls_fft156::GeneralUnit::do_gen_nd(gIn, gOut, nB, nx, ny, nz, cBits, kNorm);
}

namespace fft3d_dispatch
{
template <typename Tiling>
__aicore__ inline void RunMix11(GM_ADDR x, GM_ADDR y, const Tiling& data)
{
    auto* gx = reinterpret_cast<__gm__ float*>(x);
    auto* gy = reinterpret_cast<__gm__ float*>(y);
    switch (data.kind)
    {
        case 1U: ls156_line4(gx, gy, data.b32); break;
        case 2U: ls156_grid2x2(gx, gy, data.b32); break;
        case 3U: ls156_vol4_s(gx, gy, 1, data.ctl, data.sc); break;
        case 4U: ls156_vol4_b(gx, gy, data.b32, data.ctl, data.sc); break;
        case 5U: ls156_vol8_s(gx, gy, 1, data.ctl, data.sc); break;
        case 6U: ls156_vol8_b(gx, gy, data.b32, data.ctl, data.sc); break;
        case 7U: ls156_pl8_s(gx, gy, 1, data.ctl, data.sc); break;
        case 8U: ls156_pl8_b(gx, gy, data.b32, data.ctl, data.sc); break;
        case 9U: ls156_r46(gx, gy, data.b32, data.ctl, data.sc); break;
        case 10U: ls156_pfa1(gx, gy, data.b32, data.ctl, data.sc); break;
        case 11U: ls156_pfa2(gx, gy, data.b32, data.ctl, data.sc); break;
        default: ls156_micro(gx, gy, data.b32, data.lid, data.ctl, data.sc); break;
    }
}

template <typename Tiling>
__aicore__ inline void RunMix12(GM_ADDR x, GM_ADDR y, const Tiling& data)
{
    auto* gx = reinterpret_cast<__gm__ float*>(x);
    auto* gy = reinterpret_cast<__gm__ float*>(y);
    if (data.kind == 13U)
    {
        ls156_c64(gx, gy, data.b32, static_cast<int32_t>(data.nx), static_cast<int32_t>(data.ny),
                  static_cast<int32_t>(data.nz), data.ctl, data.sc);
    }
    else if (data.kind == 14U)
    {
        ls156_s48(gx, gy, data.b32, static_cast<int32_t>(data.nx), static_cast<int32_t>(data.ny),
                  static_cast<int32_t>(data.nz), data.ctl, data.sc);
    }
    else
    {
        ls156_gen(gx, gy, data.b, data.nx, data.ny, data.nz, data.ctl, data.sc);
    }
}
}  // namespace fft3d_dispatch

#ifndef FFT3D_BATCH_COMPLEX_OPP
extern "C" __global__ __aicore__ void fft3d_batch_complex_mix11_kernel(
    GM_ADDR x, GM_ADDR y, Fft3dBatchComplexTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    fft3d_dispatch::RunMix11(x, y, tiling);
}

extern "C" __global__ __aicore__ void fft3d_batch_complex_mix12_kernel(
    GM_ADDR x, GM_ADDR y, Fft3dBatchComplexTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    fft3d_dispatch::RunMix12(x, y, tiling);
}
#endif
