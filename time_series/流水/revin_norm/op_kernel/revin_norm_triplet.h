/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_TRIPLET_H_
#define REVIN_NORM_TRIPLET_H_

#include "revin_norm_common.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Die-Batch Sub-Engine 1: BatchTripletVaOp (C09: Zero-udiv + vmla Pairwise)
// ============================================================================
class BatchTripletVaOp {
    struct TripletUb {
        __ubuf__ float*    xIn;
        __ubuf__ float*    yOut;
        __ubuf__ float*    x0;
        __ubuf__ float*    x1;
        __ubuf__ float*    x2;
        __ubuf__ float*    mSoa;
        __ubuf__ float*    sSoa;
        __ubuf__ float*    mOut;
        __ubuf__ float*    sOut;
        __ubuf__ float*    invB;
        __ubuf__ float*    tA;
        __ubuf__ float*    tB;
        __ubuf__ float*    tC;
        __ubuf__ float*    cZero;
        __ubuf__ float*    cOne;
        __ubuf__ uint64_t* fMask;

        __aicore__ __attribute__((always_inline)) inline TripletUb()
        {
            UbArena ub;
            xIn   = ub.Alloc<float>(1536u);
            yOut  = ub.Alloc<float>(1536u);
            x0    = ub.Alloc<float>(512u);
            x1    = ub.Alloc<float>(512u);
            x2    = ub.Alloc<float>(512u);
            mSoa  = ub.Alloc<float>(512u);
            sSoa  = ub.Alloc<float>(512u);
            mOut  = ub.Alloc<float>(512u);
            sOut  = ub.Alloc<float>(512u);
            invB  = ub.Alloc<float>(512u);
            tA    = ub.Alloc<float>(512u);
            tB    = ub.Alloc<float>(512u);
            tC    = ub.Alloc<float>(512u);
            cZero = ub.AllocTight<float>(64u);
            cOne  = ub.AllocTight<float>(64u);
            fMask = ub.AllocTight<uint64_t>(32u);
        }
    };

    static __aicore__ __attribute__((always_inline)) inline void FillDeinterleaveQuad(
        uint64_t* d, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)
    {
        d[0] = a0;
        d[1] = a0 + 32ULL;
        d[2] = a0 + 256ULL;
        d[3] = a0 + 288ULL;
        d[4] = a1;
        d[5] = a1 + 32ULL;
        d[6] = a1 + 256ULL;
        d[7] = a1 + 288ULL;
        d[8] = a2;
        d[9] = a2 + 32ULL;
        d[10] = a2 + 256ULL;
        d[11] = a2 + 288ULL;
        d[12] = a3;
        d[13] = a3 + 32ULL;
        d[14] = a3 + 256ULL;
        d[15] = a3 + 288ULL;
    }

    static __aicore__ __attribute__((always_inline)) inline void Deinterleave3x2(
        uint64_t xB, uint64_t p0, uint64_t p1, uint64_t p2, uint8_t nT)
    {
        uint64_t s[16];
        uint64_t d[16];
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            s[k] = xB + k * 96ULL;
        }
        FillDeinterleaveQuad(d, p0 + 0ULL, p1 + 0ULL, p2 + 0ULL, p0 + 512ULL);
        set_va_reg_sb(VA0, d);
        set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s);
        set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 2, 48);

        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            s[k] += 32ULL;
        }
        FillDeinterleaveQuad(d, p1 + 512ULL, p2 + 512ULL, p0 + 1024ULL, p1 + 1024ULL);
        set_va_reg_sb(VA0, d);
        set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s);
        set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 2, 48);

        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            s[k] += 32ULL;
        }
        FillDeinterleaveQuad(d, p2 + 1024ULL, p0 + 1536ULL, p1 + 1536ULL, p2 + 1536ULL);
        set_va_reg_sb(VA0, d);
        set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s);
        set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 2, 48);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void PackStat2(
        uint64_t soaB, uint64_t outB, uint8_t nT)
    {
        uint64_t s[16];
        uint64_t d[16];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            s[k] = soaB + k * 256ULL;
            s[k + 8u] = soaB + k * 256ULL + 32ULL;
        }
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            d[2u * k] = outB + k * 32ULL;
            d[2u * k + 1u] = outB + (k + 8u) * 32ULL;
            d[8u + 2u * k] = outB + (k + 4u) * 32ULL;
            d[8u + 2u * k + 1u] = outB + (k + 12u) * 32ULL;
        }
        set_va_reg_sb(VA0, d);
        set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s);
        set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 16, 2);
    }

    static __aicore__ __attribute__((always_inline)) inline void Interleave3x2(
        uint64_t yB, uint64_t p0, uint64_t p1, uint64_t p2, uint8_t nT)
    {
        uint64_t s[16];
        uint64_t d[16];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            d[2u * k] = yB + k * 96ULL;
            d[2u * k + 1u] = yB + (k + 8u) * 96ULL;
            d[8u + 2u * k] = yB + (k + 4u) * 96ULL;
            d[8u + 2u * k + 1u] = yB + (k + 12u) * 96ULL;
        }
        s[0] = p0 + 0ULL;   s[1] = p0 + 256ULL; s[2] = p1 + 0ULL;   s[3] = p1 + 256ULL;
        s[4] = p2 + 0ULL;   s[5] = p2 + 256ULL; s[6] = p0 + 512ULL; s[7] = p0 + 768ULL;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) { s[k + 8u] = s[k] + 32ULL; }
        set_va_reg_sb(VA0, d); set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s); set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 48, 2);

        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) { d[k] += 32ULL; }
        s[0] = p1 + 512ULL;  s[1] = p1 + 768ULL;  s[2] = p2 + 512ULL;  s[3] = p2 + 768ULL;
        s[4] = p0 + 1024ULL; s[5] = p0 + 1280ULL; s[6] = p1 + 1024ULL; s[7] = p1 + 1280ULL;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) { s[k + 8u] = s[k] + 32ULL; }
        set_va_reg_sb(VA0, d); set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s); set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 48, 2);

        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) { d[k] += 32ULL; }
        s[0] = p2 + 1024ULL; s[1] = p2 + 1280ULL; s[2] = p0 + 1536ULL; s[3] = p0 + 1792ULL;
        s[4] = p1 + 1536ULL; s[5] = p1 + 1792ULL; s[6] = p2 + 1536ULL; s[7] = p2 + 1792ULL;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) { s[k + 8u] = s[k] + 32ULL; }
        set_va_reg_sb(VA0, d); set_va_reg_sb(VA1, d + 8);
        set_va_reg_sb(VA2, s); set_va_reg_sb(VA3, s + 8);
        scatter_vnchwconv_b32(VA0, VA2, nT, 48, 2);
    }

    static __aicore__ __attribute__((always_inline)) inline void RepairNanMeanAndCenter(
        const TripletUb& u, __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2)
    {
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vcmpv_eq(m0, u.x0, u.x0, 8, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(m1, u.x1, u.x1, 8, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(m2, u.x2, u.x2, 8, 1, 1, 1, 8, 8, 8);
        set_cmpmask(u.cZero);
        pipe_barrier(PIPE_V);

        vsel(u.tA, u.x0, m0, 8, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.tB, u.x1, m1, 8, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.tC, u.x2, m2, 8, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vadd(u.tA, u.tA, u.tB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(u.mSoa, u.tA, u.tC, 8, 1, 1, 1, 8, 8, 8);

        vsel(u.tA, u.cOne, m0, 8, 1, 1, 1, 8, 0, 8, 1);
        vsel(u.tB, u.cOne, m1, 8, 1, 1, 1, 8, 0, 8, 1);
        vsel(u.tC, u.cOne, m2, 8, 1, 1, 1, 8, 0, 8, 1);
        pipe_barrier(PIPE_V);
        vadd(u.tA, u.tA, u.tB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(u.invB, u.tA, u.tC, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vdiv(u.mSoa, u.mSoa, u.invB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(u.x0, u.x0, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.x1, u.x1, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.x2, u.x2, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void RepairNanVarAndInv(
        const TripletUb& u, __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, float eps)
    {
        vsel(u.tA, u.x0, m0, 8, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.tB, u.x1, m1, 8, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.tC, u.x2, m2, 8, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vmul(u.tA, u.tA, u.tA, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(u.tA, u.tB, u.tB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(u.tA, u.tC, u.tC, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(u.tA, u.tA, u.invB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsqrt(u.sSoa, u.tA, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(u.tA, u.sSoa, eps, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(u.invB, u.cOne, u.tA, 8, 1, 1, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((cold, noinline)) void RepairNanTripletsVec(
        __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t b0, uint32_t nb, float eps)
    {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        TripletUb u;
        const uint32_t nCh = nb * 2u;
        const uint32_t nEl = nb * 6u;
        const uint8_t nT = static_cast<uint8_t>(((nb >> 2) + 15u) >> 4);
        const uint64_t p0 = reinterpret_cast<uint64_t>(u.x0);
        const uint64_t p1 = reinterpret_cast<uint64_t>(u.x1);
        const uint64_t p2 = reinterpret_cast<uint64_t>(u.x2);

        Deinterleave3x2(reinterpret_cast<uint64_t>(u.xIn), p0, p1, p2, nT);
        __ubuf__ uint8_t* m0 = reinterpret_cast<__ubuf__ uint8_t*>(u.fMask);
        __ubuf__ uint8_t* m1 = reinterpret_cast<__ubuf__ uint8_t*>(u.fMask + 8u);
        __ubuf__ uint8_t* m2 = reinterpret_cast<__ubuf__ uint8_t*>(u.fMask + 16u);
        RepairNanMeanAndCenter(u, m0, m1, m2);
        RepairNanVarAndInv(u, m0, m1, m2, eps);

        vmul(u.x0, u.x0, u.invB, 8, 1, 1, 1, 8, 8, 8);
        vmul(u.x1, u.x1, u.invB, 8, 1, 1, 1, 8, 8, 8);
        vmul(u.x2, u.x2, u.invB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        PackStat2(reinterpret_cast<uint64_t>(u.mSoa), reinterpret_cast<uint64_t>(u.mOut), nT);
        PackStat2(reinterpret_cast<uint64_t>(u.sSoa), reinterpret_cast<uint64_t>(u.sOut), nT);
        Interleave3x2(reinterpret_cast<uint64_t>(u.yOut), p0, p1, p2, nT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(mG + static_cast<uint64_t>(b0) * 2u, u.mOut, 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
        copy_ubuf_to_gm(sG + static_cast<uint64_t>(b0) * 2u, u.sOut, 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
        copy_ubuf_to_gm(yG + static_cast<uint64_t>(b0) * 6u, u.yOut, 0, 1, static_cast<uint16_t>(nEl >> 3), 0, 0);
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputePairwiseMeanAndDiff(
        const TripletUb& u, __gm__ float* mG, uint32_t b0, uint32_t nCh, uint8_t nT)
    {
        float inv3 = 1.0f / 3.0f;
        vsub(u.tA, u.x0, u.x1, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.tB, u.x1, u.x2, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.tC, u.x2, u.x0, 8, 1, 1, 1, 8, 8, 8);
        vadd(u.mSoa, u.x0, u.x1, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.tA, u.tA, u.tA, 8, 1, 1, 1, 8, 8, 8);
        vmul(u.tB, u.tB, u.tB, 8, 1, 1, 1, 8, 8, 8);
        vadd(u.mSoa, u.mSoa, u.x2, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmla(u.tA, u.tC, u.tC, 8, 1, 1, 1, 8, 8, 8);
        vmuls(u.mSoa, u.mSoa, inv3, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        PackStat2(reinterpret_cast<uint64_t>(u.mSoa), reinterpret_cast<uint64_t>(u.mOut), nT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), u.mSoa, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        vadd(u.tA, u.tA, u.tB, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.x0, u.x0, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.x1, u.x1, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        vsub(u.x2, u.x2, u.mSoa, 8, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(mG + static_cast<uint64_t>(b0) * 2u, u.mOut, 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputePairwiseAndStore(
        const TripletUb& u, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t b0, uint32_t nCh, uint32_t nEl, uint8_t nT, float eps)
    {
        float inv3 = 1.0f / 3.0f;
        ComputePairwiseMeanAndDiff(u, mG, b0, nCh, nT);

        vsqrt(u.tA, u.tA, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(u.sSoa, u.tA, inv3, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        PackStat2(reinterpret_cast<uint64_t>(u.sSoa), reinterpret_cast<uint64_t>(u.sOut), nT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        vadds(u.tA, u.sSoa, eps, 8, 1, 1, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(sG + static_cast<uint64_t>(b0) * 2u, u.sOut, 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
        pipe_barrier(PIPE_V);

        vdiv(u.invB, u.cOne, u.tA, 8, 1, 1, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(u.x0, u.x0, u.invB, 8, 1, 1, 1, 8, 8, 8);
        vmul(u.x1, u.x1, u.invB, 8, 1, 1, 1, 8, 8, 8);
        vmul(u.x2, u.x2, u.invB, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        Interleave3x2(
            reinterpret_cast<uint64_t>(u.yOut), reinterpret_cast<uint64_t>(u.x0),
            reinterpret_cast<uint64_t>(u.x1), reinterpret_cast<uint64_t>(u.x2), nT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(yG + static_cast<uint64_t>(b0) * 6u, u.yOut, 0, 1, static_cast<uint16_t>(nEl >> 3), 0, 0);
    }

public:
    __aicore__ __attribute__((always_inline)) inline void Run(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t baseT, uint32_t remT, float eps)
    {
        const uint32_t wid = static_cast<uint32_t>(get_block_idx());
        const uint32_t t0 = wid * baseT + ((wid < remT) ? wid : remT);
        const uint32_t tCnt = baseT + ((wid < remT) ? 1u : 0u);
        if (tCnt == 0u || (tCnt << 4) > 256u) {
            return;
        }

        const uint32_t b0 = t0 << 4;
        const uint32_t nb = tCnt << 4;
        const uint32_t nCh = nb * 2u;
        const uint32_t nEl = nb * 6u;
        const uint32_t nGrp = nb >> 2;
        const uint8_t nT = static_cast<uint8_t>((nGrp + 15u) >> 4);

        TripletUb u;
        copy_gm_to_ubuf(
            u.xIn, const_cast<__gm__ float*>(xG + static_cast<uint64_t>(b0) * 6u),
            0, 1, static_cast<uint16_t>(nEl >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        Deinterleave3x2(
            reinterpret_cast<uint64_t>(u.xIn), reinterpret_cast<uint64_t>(u.x0),
            reinterpret_cast<uint64_t>(u.x1), reinterpret_cast<uint64_t>(u.x2), nT);
        ComputePairwiseAndStore(u, yG, mG, sG, b0, nCh, nEl, nT, eps);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        const uint64_t need = (nGrp >= 64u) ? ~0ULL : ((1ULL << nGrp) - 1ULL);
        const uint64_t allOk = u.fMask[0] & u.fMask[1] & u.fMask[2] & u.fMask[3]
                             & u.fMask[4] & u.fMask[5] & u.fMask[6] & u.fMask[7];
        if (__builtin_expect((allOk & need) != need, 0)) {
            RepairNanTripletsVec(yG, mG, sG, b0, nb, eps);
        }
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_TRIPLET_H_
