/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsNeighborListPbc {
namespace NsDirect {

constexpr uint32_t kVecTileMax       = 5376U;
constexpr uint32_t kBrcbAxisStride   = 768U;
constexpr uint32_t kOffBoxMeta       =      0U;
constexpr uint32_t kOffGatherX       =    256U;
constexpr uint32_t kOffCurCnt        =   1280U;
constexpr uint32_t kOffXJ            =   1536U;
constexpr uint32_t kOffFJ64          =   3072U;
constexpr uint32_t kOffXJLo          =   4608U;
constexpr uint32_t kOffSeq1Row       =   7680U;
constexpr uint32_t kOffNextMask      =   8704U;
constexpr uint32_t kOffConstSel      =   9472U;
constexpr uint32_t kOffBaseMask      =   9600U;
constexpr uint32_t kOffValidM        =  10368U;
constexpr uint32_t kOffMask0         =  11136U;
constexpr uint32_t kOffMask1         =  11904U;
constexpr uint32_t kOffMask2         =  12672U;
constexpr uint32_t kOffGuardBuf      =  13440U;
constexpr uint32_t kOffTieMask       =  14208U;
constexpr uint32_t kOffConstOnes     =  15104U;
constexpr uint32_t kOffPosChunk      =  15360U;
constexpr uint32_t kOffPrepW0        =  18432U;
constexpr uint32_t kOffPrepW1        =  21504U;
constexpr uint32_t kOffPrepW2        =  24576U;
constexpr uint32_t kOffPrepW3        =  27648U;
constexpr uint32_t kOffPrepW4        =  30720U;
constexpr uint32_t kOffPrepW5        =  33792U;
constexpr uint32_t kOffPrepSHi       =  36864U;
constexpr uint32_t kOffPrepSLo       =  39936U;
constexpr uint32_t kOffPrepQHi       =  43008U;
constexpr uint32_t kOffPrepQLo       =  46080U;
constexpr uint32_t kOffD2            =  15360U;
constexpr uint32_t kOffBrcb          =  16384U;
constexpr uint32_t kOffDF            =  37376U;
constexpr uint32_t kOffNShift        = 102400U;
constexpr uint32_t kOffGuardTmp      = 166912U;
constexpr uint32_t kOffNegD2         =  37376U;
constexpr uint32_t kOffSeqTile       =  59392U;
constexpr uint32_t kOffMaskedIdx     =  59392U;
constexpr uint32_t kOffPropA         =  81408U;
constexpr uint32_t kOffPropB         = 124928U;
constexpr uint32_t kOffSortedD       =  15360U;
constexpr uint32_t kOffSortedI       =  37376U;
constexpr uint32_t kOffPackIdx       =  59392U;
constexpr uint32_t kOffPackDist      =  81408U;
constexpr uint32_t kOffShiftD        =  59392U;
constexpr uint32_t kOffDiffD         =  81408U;
constexpr uint32_t kOffNearRepBase   =  37376U;
constexpr uint32_t kOffNearRepStride =   6656U;
constexpr uint32_t kOffNearColJ      =  97280U;
constexpr uint32_t kOffNearRowT      = 107520U;
constexpr uint32_t kOffNearIOff      = 117760U;
constexpr uint32_t kOffNearJOff      = 128000U;
constexpr uint32_t kOffTieRepBase    =  59392U;
constexpr uint32_t kOffTieRepStride  =   8704U;
constexpr uint32_t kOffRepNegD       =  59392U;
constexpr uint32_t kOffRepMaskJ      =  69120U;
constexpr uint32_t kOffRepOutD       =  78848U;
constexpr uint32_t kOffRepOutI       =  89088U;
constexpr uint32_t kOffRepPropA      =  98816U;
constexpr uint32_t kOffRepPropB      = 117760U;
constexpr uint32_t kOffRepS16D       = 117760U;
constexpr uint32_t kOffRepS16I       = 124416U;
constexpr uint32_t kOffPackJ         = 139264U;
constexpr uint32_t kOffPackIOff      = 150016U;
constexpr uint32_t kOffPackJOff      = 160768U;
constexpr uint32_t kOffPackOutD      = 171520U;
constexpr uint32_t kOffPackValM      = 182272U;
constexpr uint32_t kOffRowTieCnt     = 185088U;
constexpr uint32_t kOffTmpBrcbI      = 185344U;

template <typename T>
__aicore__ inline __ubuf__ T* DUbAt(__ubuf__ uint8_t* pUB, uint32_t off)
{
    return reinterpret_cast<__ubuf__ T*>(pUB + off);
}

__aicore__ inline uint64_t MaskCandWord(uint64_t w, uint32_t nVal, uint32_t baseJ, uint32_t queryI)
{
    if (nVal <= baseJ) return 0ULL;
    const uint32_t rem = nVal - baseJ;
    if (rem < 64U) w &= ((1ULL << rem) - 1ULL);
    if (queryI >= baseJ) {
        const uint32_t qRel = queryI - baseJ;
        if (qRel < 64U) w &= ~(1ULL << qRel);
    }
    return w;
}

__aicore__ inline void VecTwoSumAddOff(
    const AscendC::LocalTensor<float>& dstHi, const AscendC::LocalTensor<float>& dstLo,
    const AscendC::LocalTensor<float>& bHi, const AscendC::LocalTensor<float>& bLo,
    const AscendC::LocalTensor<float>& w2, const AscendC::LocalTensor<float>& w3,
    const AscendC::LocalTensor<float>& w4, const AscendC::LocalTensor<float>& w5,
    uint32_t reps, bool hasBLo)
{
    __ubuf__ float* pDH = reinterpret_cast<__ubuf__ float*>(dstHi.GetPhyAddr());
    __ubuf__ float* pDL = reinterpret_cast<__ubuf__ float*>(dstLo.GetPhyAddr());
    __ubuf__ float* pBH = reinterpret_cast<__ubuf__ float*>(bHi.GetPhyAddr());
    __ubuf__ float* pBL = reinterpret_cast<__ubuf__ float*>(bLo.GetPhyAddr());
    __ubuf__ float* pW2 = reinterpret_cast<__ubuf__ float*>(w2.GetPhyAddr());
    __ubuf__ float* pW3 = reinterpret_cast<__ubuf__ float*>(w3.GetPhyAddr());
    __ubuf__ float* pW4 = reinterpret_cast<__ubuf__ float*>(w4.GetPhyAddr());
    __ubuf__ float* pW5 = reinterpret_cast<__ubuf__ float*>(w5.GetPhyAddr());
    const uint8_t r8 = static_cast<uint8_t>(reps);
    float zeroF = 0.0f;
    vadd(pW2, pDH, pBH, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW2, pDH, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW2, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW5, pBH, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pDH, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    if (hasBLo) vadd(pDL, pDL, pBL, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(pW4, pW4, pW5, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(pDH, pW2, zeroF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pDL, pDL, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecDfRenormOff(
    const AscendC::LocalTensor<float>& hi, const AscendC::LocalTensor<float>& lo,
    const AscendC::LocalTensor<float>& w2, const AscendC::LocalTensor<float>& w3, uint32_t reps)
{
    __ubuf__ float* pHi = reinterpret_cast<__ubuf__ float*>(hi.GetPhyAddr());
    __ubuf__ float* pLo = reinterpret_cast<__ubuf__ float*>(lo.GetPhyAddr());
    __ubuf__ float* pW2 = reinterpret_cast<__ubuf__ float*>(w2.GetPhyAddr());
    __ubuf__ float* pW3 = reinterpret_cast<__ubuf__ float*>(w3.GetPhyAddr());
    const uint8_t r8 = static_cast<uint8_t>(reps);
    float zeroF = 0.0f;
    vadd(pW2, pHi, pLo, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW2, pHi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pLo, pLo, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(pHi, pW2, zeroF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((noinline)) void ComputeBoxInv48Lazy(__ubuf__ float* pMeta)
{
    DfPair det = DfMake(0.0f, 0.0f);
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 3; ++r) {
        const int r1 = (r == 2) ? 0 : (r + 1), r2 = (r == 0) ? 2 : (r - 1);
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 3; ++c) {
            const float lv = pMeta[r * 3 + c];
            const int c1 = (c == 2) ? 0 : (c + 1), c2 = (c == 0) ? 2 : (c - 1);
            const DfPair cof = DfSub(DfTwoProd(pMeta[r1 * 3 + c1], pMeta[r2 * 3 + c2]),
                                     DfTwoProd(pMeta[r1 * 3 + c2], pMeta[r2 * 3 + c1]));
            pMeta[16 + c * 3 + r] = cof.hi;
            pMeta[25 + c * 3 + r] = cof.lo;
            if (r == 0) det = DfAdd(det, DfMulF(cof, lv));
        }
    }
    const DfPair invDet = DfDiv(DfMake(1.0f, 0.0f), det);
    #pragma clang loop unroll(disable)
    for (int m = 0; m < 9; ++m) {
        const DfPair iv = DfMul(DfMake(pMeta[16 + m], pMeta[25 + m]), invDet);
        pMeta[16 + m] = iv.hi; pMeta[25 + m] = iv.lo;
    }
    pMeta[58] = 1.0f;
}

__aicore__ inline void ComputeBoxInvTriStats(__ubuf__ float* pMeta, float rCut)
{
    const DfPair rCutSq = DfTwoProd(rCut, rCut);
    pMeta[11] = rCutSq.hi; pMeta[12] = rCutSq.lo;
    const float a00 = pMeta[0], a01 = pMeta[1], a02 = pMeta[2];
    const float a10 = pMeta[3], a11 = pMeta[4], a12 = pMeta[5];
    const float a20 = pMeta[6], a21 = pMeta[7], a22 = pMeta[8];
    const float c00 = a11 * a22 - a12 * a21, c01 = a12 * a20 - a10 * a22, c02 = a10 * a21 - a11 * a20;
    const float invDet = 1.0f / (a00 * c00 + a01 * c01 + a02 * c02);
    const float iv[9] = {
        c00 * invDet, (a02 * a21 - a01 * a22) * invDet, (a01 * a12 - a02 * a11) * invDet,
        c01 * invDet, (a00 * a22 - a02 * a20) * invDet, (a02 * a10 - a00 * a12) * invDet,
        c02 * invDet, (a01 * a20 - a00 * a21) * invDet, (a00 * a11 - a01 * a10) * invDet
    };
    const float av[9] = { a00, a01, a02, a10, a11, a12, a20, a21, a22 };
    float mi = 0.0f, mb = 0.0f, minNz = 1.0e30f;
    bool allExact = true;
    #pragma clang loop unroll(full)
    for (int m = 0; m < 9; ++m) {
        pMeta[16 + m] = iv[m];
        const float ai = (iv[m] < 0.0f) ? (-iv[m]) : iv[m], ab = (av[m] < 0.0f) ? (-av[m]) : av[m];
        if (ai > mi) mi = ai;
        if (ab > mb) mb = ab;
        if (ab > 0.0f && ab < minNz) minNz = ab;
        if (DfSplit(av[m]).lo != 0.0f) allExact = false;
    }
    pMeta[13] = mi; pMeta[14] = 0.0f; pMeta[56] = 0.0f; pMeta[57] = minNz;
    pMeta[59] = allExact ? 1.0f : 0.0f; pMeta[63] = mb; pMeta[62] = 0.0f;
    const float rCutSqF = rCut * rCut;
    uint32_t gm = 0U;
    if (rCutSqF * (iv[0] * iv[0] + iv[3] * iv[3] + iv[6] * iv[6]) >= 0.2495f) gm |= 1U;
    if (rCutSqF * (iv[1] * iv[1] + iv[4] * iv[4] + iv[7] * iv[7]) >= 0.2495f) gm |= 2U;
    if (rCutSqF * (iv[2] * iv[2] + iv[5] * iv[5] + iv[8] * iv[8]) >= 0.2495f) gm |= 4U;
    reinterpret_cast<__ubuf__ uint32_t*>(pMeta)[61U] = gm;
}

__aicore__ inline void ComputeBoxInvDirect(__ubuf__ float* pMeta, float rCut)
{
    __ubuf__ const uint32_t* pMetaU = reinterpret_cast<__ubuf__ const uint32_t*>(pMeta);
    const bool isOrtho = (((pMetaU[1] | pMetaU[2] | pMetaU[3] | pMetaU[5] | pMetaU[6] | pMetaU[7]) & 0x7FFFFFFFU) == 0U);
    pMeta[9] = isOrtho ? 1.0f : 0.0f; pMeta[10] = rCut * rCut; pMeta[58] = 0.0f;
    if (__builtin_expect(isOrtho, 1)) {
        const float b0 = pMeta[0], b4 = pMeta[4], b8 = pMeta[8];
        const float i0 = 1.0f / b0;
        pMeta[16] = i0; pMeta[20] = (b4 == b0) ? i0 : (1.0f / b4); pMeta[24] = (b8 == b0) ? i0 : (1.0f / b8);
        return;
    }
    ComputeBoxInvTriStats(pMeta, rCut);
}

template <uint32_t kCLen>
__aicore__ inline void InitDirectStaticTables(__ubuf__ uint8_t* pUB, uint32_t N)
{
    __ubuf__ int32_t* pOffX = DUbAt<int32_t>(pUB, kOffGatherX), *pSeq = DUbAt<int32_t>(pUB, kOffSeq1Row);
    __ubuf__ float* pSelC = DUbAt<float>(pUB, kOffConstSel);
    __ubuf__ int32_t* pNextMask = DUbAt<int32_t>(pUB, kOffNextMask);
    DUbAt<uint32_t>(pUB, kOffNextMask)[0] = 0xFFFFFFFEU;
    uint64_t sq = 0x0000000100000000ULL, po = 0x0000000C00000000ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0U; k < 4U; ++k) {
        DUbAt<uint64_t>(pUB, kOffSeq1Row)[k] = sq; sq += 0x0000000200000002ULL;
        DUbAt<uint64_t>(pUB, kOffGatherX)[k] = po; po += 0x0000001800000018ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
    float oneInit = 1.0f, negInfInit = -__builtin_inff(), zeroInit = 0.0f;
    vector_dup(DUbAt<float>(pUB, kOffConstOnes), oneInit, 1U, 1U, 1U, 8U, 0U);
    vector_dup(DUbAt<int32_t>(pUB, kOffBaseMask), int32_t(0), 3U, 1U, 1U, 8U, 0U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    vector_dup(pNextMask + 64U, int32_t(-1), 2U, 1U, 1U, 8U, 0U);
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(pSelC, negInfInit, 1U, 1U, 1U, 8U, 0U);
    vector_dup(DUbAt<int32_t>(pUB, kOffConstSel) + 8U, int32_t(-1), 1U, 1U, 1U, 8U, 0U);
    vector_dup(pSelC + 16U, zeroInit, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, ~1ULL); vector_dup(pNextMask, int32_t(-1), 1U, 1U, 1U, 8U, 0U);
    set_vector_mask(0ULL, 0xFFULL); vadds(pSeq + 8U, pSeq, 8, 1U, 1U, 1U, 8U, 8U); vadds(pOffX + 8U, pOffX, 96, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL); vadds(pSeq + 16U, pSeq, 16, 1U, 1U, 1U, 8U, 8U); vadds(pOffX + 16U, pOffX, 192, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(pSeq + 32U, pSeq, 32, 1U, 1U, 1U, 8U, 8U); vadds(pOffX + 32U, pOffX, 384, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    if (N < kCLen) { vmins(pOffX, pOffX, static_cast<int32_t>((N - 1U) * 12U), static_cast<uint8_t>(kCLen >> 6U), 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V); }
}

} // namespace NsDirect
} // namespace NsNeighborListPbc
