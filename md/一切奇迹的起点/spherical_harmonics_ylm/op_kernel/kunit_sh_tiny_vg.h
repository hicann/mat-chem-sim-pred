/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_TINY_VG_H
#define QIJI_SH_TINY_VG_H

#include "kunit_sh_vec_poly.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void ShTinyReduceAndStore(
    uint64_t soaB, uint64_t aosB, __ubuf__ float* pOut, __ubuf__ uint64_t* pMask,
    __gm__ float* o, int raw, int n8, int numCh) {
    ShPackSoaToAos16(soaB, aosB, 64, numCh, n8);
    pipe_barrier(PIPE_V);
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(pOut),
        reinterpret_cast<__ubuf__ uint32_t*>(aosB),
        reinterpret_cast<__ubuf__ uint32_t*>(pMask),
        static_cast<uint8_t>(n8 >> 2), 1, 0, 8, 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ShDmaUb2Gm(o, pOut, raw * numCh);
}

__aicore__ inline void ShRunL1Tiny21(__gm__ const float* d, __gm__ float* o, int64_t total) {
    if (GetBlockIdx() != 0) {
        return;
    }
    constexpr int SOA_S = 64;
    int raw = static_cast<int>(total);
    int n8 = (raw + 7) & ~7;
    constexpr uint64_t IN_B = 0ULL;
    constexpr uint64_t AOS_B = 256ULL;
    constexpr uint64_t OUT_B = 1792ULL;
    constexpr uint64_t SOA_B = 2304ULL;
    constexpr uint64_t WRK_B = SOA_B + 4 * SOA_S * 4ULL;
    constexpr uint64_t MSK_B = WRK_B + 2 * SOA_S * 4ULL;

    ShInitVecState();
    __ubuf__ float* pIn = reinterpret_cast<__ubuf__ float*>(IN_B);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    __ubuf__ float* pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    __ubuf__ float* pr2 = reinterpret_cast<__ubuf__ float*>(WRK_B);
    __ubuf__ float* pt0 = pr2 + SOA_S;
    __ubuf__ uint64_t* pM = reinterpret_cast<__ubuf__ uint64_t*>(MSK_B);

    ShDmaGm2UbAl32(pIn, d, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(pSoa, k0, 1, 1, 1, 8, 8);
    vector_dup(pt0, k1, 1, 1, 1, 8, 8);
    ShInitXyzReduceMasks(pM);
    pM[12] = 0x000f000f000f000fULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    ShReduceDeinterleaveXyz(pSoa, pIn, pM, SOA_S);
    if (raw < 64) {
        ShSetMaskNorm(0ULL, (1ULL << raw) - 1ULL);
    }
    ShVecNormK1SameStride(pr2, pt0, pSoa + 3 * SOA_S, pSoa + SOA_S, pSoa + 2 * SOA_S);
    if (raw < 64) {
        ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    pipe_barrier(PIPE_V);
    ShTinyReduceAndStore(SOA_B, AOS_B, pOut, pM + 12, o, raw, n8, 4);
}

__aicore__ inline void ShBuildL1PackIdx64(
    __ubuf__ uint32_t* pPk, uint64_t soaStrideB, int raw, uint8_t r4) {
    __ubuf__ uint64_t* pk64 = reinterpret_cast<__ubuf__ uint64_t*>(pPk);
    pk64[0] = (soaStrideB << 32) | 0ULL;
    pk64[1] = ((3 * soaStrideB) << 32) | (2 * soaStrideB);
    pk64[2] = ((soaStrideB + 4ULL) << 32) | 4ULL;
    pk64[3] = ((3 * soaStrideB + 4ULL) << 32) | (2 * soaStrideB + 4ULL);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    __ubuf__ int32_t* pkI = reinterpret_cast<__ubuf__ int32_t*>(pPk);
    int32_t s8 = 8;
    int32_t s16 = 16;
    int32_t s32 = 32;
    int32_t s64 = 64;
    int32_t s128 = 128;
    vadds(pkI + 8, pkI, s8, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pkI + 16, pkI, s16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pkI + 32, pkI, s32, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pkI + 64, pkI, s64, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pkI + 128, pkI, s128, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    int validF = raw * 4;
    int totalF = static_cast<int>(r4) * 64;
    if (validF < totalF) {
        int base = (static_cast<int>(r4) - 1) * 64;
        int rem = validF - base;
        uint32_t zeroU = 0U;
        ShSetMaskNorm(0ULL, ~((1ULL << rem) - 1ULL));
        vector_dup(pPk + base, zeroU, 1, 1, 1, 8, 8);
        ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void ShRunL1Vg64(
    __gm__ const float* d, __gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    constexpr int MAX_N = 64;
    constexpr int SOA_S = 72;
    int raw = static_cast<int>(rg.end - rg.begin);
    uint8_t r4 = static_cast<uint8_t>((raw * 4 + 63) >> 6);
    constexpr uint64_t IN_B = 0ULL;
    constexpr uint64_t OUT_B = (3 * MAX_N * 4ULL + 255ULL) & ~255ULL;
    constexpr uint64_t SOA_B = OUT_B + 4 * MAX_N * 4ULL;
    constexpr uint64_t WRK_B = SOA_B + 4 * SOA_S * 4ULL;
    constexpr uint64_t DE_B = (WRK_B + 2 * 72 * 4ULL + 31ULL) & ~31ULL;
    constexpr uint64_t PK_B = DE_B + MAX_N * 4ULL + 256ULL;

    ShInitVecState();
    __ubuf__ float* pIn = reinterpret_cast<__ubuf__ float*>(IN_B);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    __ubuf__ float* pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    __ubuf__ float* pr2 = reinterpret_cast<__ubuf__ float*>(WRK_B);
    __ubuf__ float* pt0 = pr2 + 72;
    __ubuf__ uint32_t* pDe = reinterpret_cast<__ubuf__ uint32_t*>(DE_B);
    __ubuf__ uint32_t* pPk = reinterpret_cast<__ubuf__ uint32_t*>(PK_B);

    ShDmaGm2UbAl32(pIn, d + rg.begin * 3, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(pSoa, k0, 1, 1, 1, 8, 8);
    vector_dup(pt0, k1, 1, 1, 1, 8, 8);
    ShBuildGatherIdx64(pDe, raw);
    ShBuildL1PackIdx64(pPk, static_cast<uint64_t>(SOA_S) * 4ULL, raw, r4);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ShGatherXyzSoa(pSoa, pDe, static_cast<uint32_t>(IN_B), SOA_S);
    ShVecNormK1SameStride(pr2, pt0, pSoa + 3 * SOA_S, pSoa + SOA_S, pSoa + 2 * SOA_S);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pOut), pPk, static_cast<uint32_t>(SOA_B), 8, r4);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ShDmaUb2Gm(o + rg.begin * 4, pOut, raw * 4);
}

__aicore__ inline void ShVecComputeL2Tiny(__ubuf__ float* pWrk, __ubuf__ float* pSoa) {
    constexpr int SOA_S = 64;
    constexpr int W_S = 64;
    float k21 = ShVecCoeff::ck21;
    float k22 = ShVecCoeff::ck22;
    float k22x2 = ShVecCoeff::ck22x2;
    float k20a = ShVecCoeff::ck20a;
    float k20b = ShVecCoeff::ck20b;
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pr2 = pWrk + 0 * W_S;
    __ubuf__ float* pt0 = pWrk + 1 * W_S;
    __ubuf__ float* pt1 = pWrk + 2 * W_S;
    __ubuf__ float* px2 = pWrk + 3 * W_S;
    __ubuf__ float* py2 = pWrk + 4 * W_S;
    __ubuf__ float* pz2 = pWrk + 5 * W_S;

    ShVecNormK1SameStride(pr2, pt0, px, py, pz);
    pipe_barrier(PIPE_V);
    vmul(px2, px, px, 1, 1, 1, 1, 8, 8, 8);
    vmul(py2, py, py, 1, 1, 1, 1, 8, 8, 8);
    vmul(pz2, pz, pz, 1, 1, 1, 1, 8, 8, 8);
    vmul(pt1, px, py, 1, 1, 1, 1, 8, 8, 8);
    vmuls(pt0, pz, k21, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(pSoa + 8 * SOA_S, px2, py2, 1, 1, 1, 1, 8, 8, 8);
    vmuls(pSoa + 4 * SOA_S, pt1, k22x2, 1, 1, 1, 8, 8);
    vmuls(pSoa + 6 * SOA_S, pz2, k20a, 1, 1, 1, 8, 8);
    vmul(pSoa + 5 * SOA_S, py, pt0, 1, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 7 * SOA_S, px, pt0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(pSoa + 8 * SOA_S, pSoa + 8 * SOA_S, k22, 1, 1, 1, 8, 8);
    vadds(pSoa + 6 * SOA_S, pSoa + 6 * SOA_S, k20b, 1, 1, 1, 8, 8);
}

__aicore__ inline void ShRunL2Tiny21(__gm__ const float* d, __gm__ float* o, int64_t total) {
    if (GetBlockIdx() != 0) {
        return;
    }
    constexpr int SOA_S = 64;
    constexpr int W_S = 64;
    int raw = static_cast<int>(total);
    int n8 = (raw + 7) & ~7;
    constexpr uint64_t IN_B = 0ULL;
    constexpr uint64_t AOS_B = 256ULL;
    constexpr uint64_t OUT_B = 1792ULL;
    constexpr uint64_t SOA_B = 2816ULL;
    constexpr uint64_t WRK_B = SOA_B + 9 * SOA_S * 4ULL;
    constexpr uint64_t MSK_B = WRK_B + 6 * W_S * 4ULL;

    ShInitVecState();
    __ubuf__ float* pIn = reinterpret_cast<__ubuf__ float*>(IN_B);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    __ubuf__ float* pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    __ubuf__ float* pWrk = reinterpret_cast<__ubuf__ float*>(WRK_B);
    __ubuf__ uint64_t* pM = reinterpret_cast<__ubuf__ uint64_t*>(MSK_B);

    ShDmaGm2UbAl32(pIn, d, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(pSoa, k0, 1, 1, 1, 8, 8);
    vector_dup(pWrk + W_S, k1, 1, 1, 1, 8, 8);
    ShInitXyzReduceMasks(pM);
    pM[12] = 0x01ff01ff01ff01ffULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    ShReduceDeinterleaveXyz(pSoa, pIn, pM, SOA_S);
    if (raw < 64) {
        ShSetMaskNorm(0ULL, (1ULL << raw) - 1ULL);
    }
    ShVecComputeL2Tiny(pWrk, pSoa);
    if (raw < 64) {
        ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    pipe_barrier(PIPE_V);
    ShTinyReduceAndStore(SOA_B, AOS_B, pOut, pM + 12, o, raw, n8, 9);
}

__aicore__ inline void ShRunL3Tiny21(__gm__ const float* d, __gm__ float* o, int64_t total) {
    if (GetBlockIdx() != 0) {
        return;
    }
    constexpr int SOA_S = 64;
    constexpr int W_S = 64;
    int n = static_cast<int>(total);
    int n8 = (n + 7) & ~7;
    constexpr uint64_t IN_B = 0ULL;
    constexpr uint64_t OUT_B = 256ULL;
    constexpr uint64_t SOA_B = 1792ULL;
    constexpr uint64_t WRK_B = SOA_B + 16 * SOA_S * 4ULL;
    constexpr uint64_t K1_B = WRK_B + 6 * W_S * 4ULL;
    constexpr uint64_t MSK_B = K1_B + 256ULL;

    ShInitVecState();
    __ubuf__ float* pIn = reinterpret_cast<__ubuf__ float*>(IN_B);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    __ubuf__ float* pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    __ubuf__ float* pWrk = reinterpret_cast<__ubuf__ float*>(WRK_B);
    __ubuf__ float* pK1 = reinterpret_cast<__ubuf__ float*>(K1_B);
    __ubuf__ uint64_t* pM = reinterpret_cast<__ubuf__ uint64_t*>(MSK_B);

    ShDmaGm2UbAl32(pIn, d, n * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(pSoa, k0, 1, 1, 1, 8, 8);
    vector_dup(pK1, k1, 1, 1, 1, 8, 8);
    ShInitXyzReduceMasks(pM);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    ShReduceDeinterleaveXyz(pSoa, pIn, pM, SOA_S);
    if (n < 64) {
        ShSetMaskNorm(0ULL, (1ULL << n) - 1ULL);
    }
    ShVecComputeL3K1<SOA_S, W_S>(pWrk, pSoa, pK1, 1);
    if (n < 64) {
        ShSetMaskNorm(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    pipe_barrier(PIPE_V);
    ShPackSoaToAos16(SOA_B, OUT_B, SOA_S, 16, n8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ShDmaUb2GmBlk32(o, pOut, static_cast<uint16_t>(n * 2));
}

__aicore__ inline void ShRunL3Vg64(
    __gm__ const float* d, __gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    constexpr int MAX_N = 64;
    constexpr int W_S = 72;
    constexpr int SOA_S = 72;
    int raw = static_cast<int>(rg.end - rg.begin);
    int n8 = (raw + 7) & ~7;
    constexpr uint64_t IN_B = 0ULL;
    constexpr uint64_t OUT_B = 1024ULL;
    constexpr uint64_t SOA_B = OUT_B + 16 * MAX_N * 4ULL;
    constexpr uint64_t IDX_B = SOA_B + 16 * SOA_S * 4ULL;
    constexpr uint64_t K1_B = IDX_B + 512ULL;

    ShInitVecState();
    __ubuf__ float* pIn = reinterpret_cast<__ubuf__ float*>(IN_B);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    __ubuf__ float* pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(IDX_B);
    __ubuf__ float* pK1 = reinterpret_cast<__ubuf__ float*>(K1_B);

    ShDmaGm2UbAl32(pIn, d + rg.begin * 3, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(pSoa, k0, 1, 1, 1, 8, 8);
    vector_dup(pK1, k1, 1, 1, 1, 8, 8);
    ShBuildGatherIdx64(pIdx, raw);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ShGatherXyzSoa(pSoa, pIdx, static_cast<uint32_t>(IN_B), SOA_S);
    ShVecComputeL3K1<SOA_S, W_S>(pOut, pSoa, pK1, 1);
    pipe_barrier(PIPE_V);
    ShPackSoaToAos16(SOA_B, OUT_B, SOA_S, 16, n8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ShDmaUb2GmBlk32(o + rg.begin * 16, pOut, static_cast<uint16_t>(raw * 2));
}

__aicore__ inline void ShPackL4Aos32(
    uint64_t soaB, uint64_t aos32B, int soaS, int n8) {
    uint64_t sP[16];
    uint64_t dP[16];
    uint8_t pReps = static_cast<uint8_t>(n8 >> 3);
    uint16_t dSt = (pReps == 1) ? 0 : 32;
    uint16_t sSt = (pReps == 1) ? 0 : 1;
    for (int i = 0; i < 16; ++i) {
        sP[i] = soaB + static_cast<uint64_t>(i * soaS * 4);
        dP[i] = aos32B + static_cast<uint64_t>(((i >> 1) * 32 + (i & 1) * 8) * 4);
    }
    set_va_reg_sb(VA0, dP);
    set_va_reg_sb(VA1, dP + 8);
    set_va_reg_sb(VA2, sP);
    set_va_reg_sb(VA3, sP + 8);
    scatter_vnchwconv_b32(VA0, VA2, pReps, dSt, sSt);
    for (int i = 0; i < 16; ++i) {
        int ch = (i < 9) ? (16 + i) : 0;
        sP[i] = soaB + static_cast<uint64_t>(ch * soaS * 4);
        dP[i] = aos32B + static_cast<uint64_t>(((i >> 1) * 32 + 16 + (i & 1) * 8) * 4);
    }
    set_va_reg_sb(VA4, dP);
    set_va_reg_sb(VA5, dP + 8);
    set_va_reg_sb(VA6, sP);
    set_va_reg_sb(VA7, sP + 8);
    scatter_vnchwconv_b32(VA4, VA6, pReps, dSt, sSt);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ShL4Vg64CompressStore(
    uint64_t soaB, uint64_t aos32B, __ubuf__ float* pOut,
    __ubuf__ uint64_t* pM, __gm__ float* dst, int soaS, int raw, int n8) {
    ShPackL4Aos32(soaB, aos32B, soaS, n8);
    vreducev2(
        reinterpret_cast<__ubuf__ uint32_t*>(pOut),
        reinterpret_cast<__ubuf__ uint32_t*>(aos32B),
        reinterpret_cast<__ubuf__ uint32_t*>(pM),
        static_cast<uint8_t>(n8 >> 1), 1, 0, 8, 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ShDmaUb2Gm(dst, pOut, raw * 25);
}

__aicore__ inline void ShRunL4Vg64(
    __gm__ const float* d, __gm__ float* o, int64_t total, int64_t chunk) {
    ShBlockRange rg = ShCalcBlockRange(total, chunk);
    if (rg.begin >= rg.end) {
        return;
    }
    constexpr int MAX_N = 64;
    constexpr int W_S = 72;
    constexpr int SOA_S = 80;
    int raw = static_cast<int>(rg.end - rg.begin);
    int n8 = (raw + 7) & ~7;
    constexpr uint64_t IN_B = 0ULL;
    constexpr uint64_t AOS32_B = 1024ULL;
    constexpr uint64_t OUT_B = AOS32_B + 32 * MAX_N * 4ULL;
    constexpr uint64_t SOA_B = OUT_B + 25 * MAX_N * 4ULL;
    constexpr uint64_t IDX_B = (SOA_B + 25 * SOA_S * 4ULL + 31ULL) & ~31ULL;
    constexpr uint64_t K1_B = IDX_B + 512ULL;
    constexpr uint64_t MSK_B = K1_B + 256ULL;

    ShInitVecState();
    __ubuf__ float* pIn = reinterpret_cast<__ubuf__ float*>(IN_B);
    __ubuf__ float* pAos = reinterpret_cast<__ubuf__ float*>(AOS32_B);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(OUT_B);
    __ubuf__ float* pSoa = reinterpret_cast<__ubuf__ float*>(SOA_B);
    __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(IDX_B);
    __ubuf__ float* pK1 = reinterpret_cast<__ubuf__ float*>(K1_B);
    __ubuf__ uint64_t* pM = reinterpret_cast<__ubuf__ uint64_t*>(MSK_B);

    ShDmaGm2UbAl32(pIn, d + rg.begin * 3, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float k0 = ShScalarCoeff::k0;
    float k1 = ShScalarCoeff::k1;
    vector_dup(pSoa, k0, 1, 1, 1, 8, 8);
    vector_dup(pK1, k1, 1, 1, 1, 8, 8);
    pM[0] = 0x01ffffff01ffffffULL;
    ShBuildGatherIdx64(pIdx, raw);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ShGatherXyzSoa(pSoa, pIdx, static_cast<uint32_t>(IN_B), SOA_S);
    ShVecComputeL4K1<SOA_S, W_S>(pAos, pSoa, pK1, 1);
    pipe_barrier(PIPE_V);
    ShL4Vg64CompressStore(SOA_B, AOS32_B, pOut, pM, o + rg.begin * 25, SOA_S, raw, n8);
}

#endif

}

#endif
