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
namespace NsCellLarge {

// Scratch layout strictly inside kCoarseTmp8F [136576 .. 161152) (24,576 B)
constexpr uint32_t kOvX     = kCoarseTmp8F +     0U;
constexpr uint32_t kOvY     = kCoarseTmp8F +  2048U;
constexpr uint32_t kOvZ     = kCoarseTmp8F +  4096U;
constexpr uint32_t kOvJ     = kCoarseTmp8F +  6144U;
constexpr uint32_t kOvD2    = kCoarseTmp8F +  8192U;
constexpr uint32_t kOvT0    = kCoarseTmp8F + 10240U;
constexpr uint32_t kOvT1    = kCoarseTmp8F + 12288U;
constexpr uint32_t kOvPropA = kCoarseTmp8F + 14336U;
constexpr uint32_t kOvPropB = kCoarseTmp8F + 18432U;
constexpr uint32_t kOvMaskA = kCoarseTmp8F + 22528U;
constexpr uint32_t kOvMaskB = kCoarseTmp8F + 22784U;
constexpr uint32_t kOvMaskC = kCoarseTmp8F + 23040U;
constexpr uint32_t kOvSum   = kCoarseTmp8F + 23296U;

struct OvGridMeta {
    int32_t actCx;
    int32_t actCy;
    int32_t oxCnt;
    int32_t oyCnt;
    int32_t gx;
    int32_t gy;
    int32_t gz;
    uint32_t offSortedX;
    uint32_t offSortedY;
    uint32_t offSortedZ;
    uint32_t offSortedJ;
    uint32_t offCellHead;
};

struct OvWinRange {
    int32_t wLoB;
    int32_t wLoE;
    int32_t wHiB;
    int32_t wHiE;
    int32_t ivLim;
};

static __aicore__ inline OvGridMeta ReadOvGridMeta(__ubuf__ const uint32_t* pU)
{
    __ubuf__ const uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    OvGridMeta g;
    g.actCx = static_cast<int32_t>(pPackU[240U]);
    g.actCy = static_cast<int32_t>(pPackU[241U]);
    g.oxCnt = static_cast<int32_t>(pPackU[246U] & 0xFFU);
    g.oyCnt = static_cast<int32_t>((pPackU[246U] >> 8U) & 0xFFU);
    g.gx = static_cast<int32_t>(pU[43]);
    g.gy = static_cast<int32_t>(pU[44]);
    g.gz = static_cast<int32_t>(pU[45]);
    const uint32_t nAln = pU[48];
    const uint32_t offTailIdx = pU[50];
    const uint32_t offTailDist = pU[51];
    g.offSortedZ = offTailIdx;
    g.offSortedJ = g.offSortedZ + nAln;
    g.offCellHead = g.offSortedJ + nAln;
    g.offSortedX = offTailDist;
    g.offSortedY = g.offSortedX + nAln;
    return g;
}

static __aicore__ inline OvWinRange DecodeOvWinRange(uint32_t winPack)
{
    OvWinRange w;
    w.wLoB = static_cast<int32_t>(winPack & 0x3FU);
    w.wLoE = static_cast<int32_t>((winPack >> 6U) & 0x3FU);
    w.wHiB = static_cast<int32_t>((winPack >> 12U) & 0x3FU);
    w.wHiE = static_cast<int32_t>((winPack >> 18U) & 0x3FU);
    w.ivLim = (w.wHiE > w.wHiB) ? 2 : 1;
    return w;
}

static __aicore__ inline int32_t WrapGridCoord(int32_t c, int32_t dim)
{
    if (c < 0) return c + dim;
    if (c >= dim) return c - dim;
    return c;
}

static __aicore__ inline uint32_t CountOvInterval(
    __gm__ const int32_t* gmCellHead, uint32_t cOff, const OvWinRange& w, int32_t iv)
{
    const uint32_t r0 = static_cast<uint32_t>(gmCellHead[cOff + static_cast<uint32_t>((iv == 0) ? w.wLoB : w.wHiB)]);
    const uint32_t r1 = static_cast<uint32_t>(gmCellHead[cOff + static_cast<uint32_t>((iv == 0) ? w.wLoE : w.wHiE)]);
    return (r1 > r0) ? (((r1 - r0) + 7U) & ~7U) : 0U;
}

static __aicore__ inline uint32_t CountOvCandWindow(
    __gm__ const int32_t* gmCellHead, const OvGridMeta& g, const OvWinRange& w)
{
    uint32_t cN = 0U;
    #pragma clang loop unroll(disable)
    for (int32_t kx = 0; kx < g.oxCnt && cN <= 512U; ++kx) {
        const int32_t tx = WrapGridCoord(g.actCx + ((kx == 0) ? 0 : ((kx == 1) ? -1 : 1)), g.gx);
        #pragma clang loop unroll(disable)
        for (int32_t ky = 0; ky < g.oyCnt && cN <= 512U; ++ky) {
            const int32_t ty = WrapGridCoord(g.actCy + ((ky == 0) ? 0 : ((ky == 1) ? -1 : 1)), g.gy);
            const uint32_t cOff = static_cast<uint32_t>((tx * g.gy + ty) * g.gz);
            #pragma clang loop unroll(disable)
            for (int32_t iv = 0; iv < w.ivLim && cN <= 512U; ++iv) {
                cN += CountOvInterval(gmCellHead, cOff, w, iv);
            }
        }
    }
    return cN;
}

static __aicore__ inline void CopyOvCellRange(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    const OvGridMeta& g, uint32_t r0, uint32_t cnt, uint32_t dstOff)
{
    const uint8_t rPad = static_cast<uint8_t>((8U - (cnt & 7U)) & 7U);
    const uint32_t bytes = cnt * 4U;
    __gm__ int32_t* gmDist = reinterpret_cast<__gm__ int32_t*>(distBAddr);
    __gm__ int32_t* gmIdx = reinterpret_cast<__gm__ int32_t*>(idxBAddr);
    copy_gm_to_ubuf_align_b32(pI + (kOvX >> 2U) + dstOff, gmDist + g.offSortedX + r0, 0, 1, bytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(pI + (kOvY >> 2U) + dstOff, gmDist + g.offSortedY + r0, 0, 1, bytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(pI + (kOvZ >> 2U) + dstOff, gmIdx + g.offSortedZ + r0, 0, 1, bytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(pI + (kOvJ >> 2U) + dstOff, gmIdx + g.offSortedJ + r0, 0, 1, bytes, 0, rPad, 0, 0);
}

static __aicore__ inline void CopyOvCandWindow(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    __gm__ const int32_t* gmCellHead, const OvGridMeta& g, const OvWinRange& w)
{
    uint32_t dstOff = 0U;
    #pragma clang loop unroll(disable)
    for (int32_t kx = 0; kx < g.oxCnt; ++kx) {
        const int32_t tx = WrapGridCoord(g.actCx + ((kx == 0) ? 0 : ((kx == 1) ? -1 : 1)), g.gx);
        #pragma clang loop unroll(disable)
        for (int32_t ky = 0; ky < g.oyCnt; ++ky) {
            const int32_t ty = WrapGridCoord(g.actCy + ((ky == 0) ? 0 : ((ky == 1) ? -1 : 1)), g.gy);
            const uint32_t cOff = static_cast<uint32_t>((tx * g.gy + ty) * g.gz);
            #pragma clang loop unroll(disable)
            for (int32_t iv = 0; iv < w.ivLim; ++iv) {
                const uint32_t r0 = static_cast<uint32_t>(gmCellHead[cOff + static_cast<uint32_t>((iv == 0) ? w.wLoB : w.wHiB)]);
                const uint32_t r1 = static_cast<uint32_t>(gmCellHead[cOff + static_cast<uint32_t>((iv == 0) ? w.wLoE : w.wHiE)]);
                if (r1 <= r0) continue;
                const uint32_t cnt = r1 - r0;
                CopyOvCellRange(pI, idxBAddr, distBAddr, g, r0, cnt, dstOff);
                dstOff += (cnt + 7U) & ~7U;
            }
        }
    }
}

// Cold pure-vector ortho Stage 1A wrap when any input coordinate lies outside [0, L) (0 hot-path bloat, <= 8 args!)
static __aicore__ __attribute__((noinline, minsize)) void WrapOrthoAtomsStage1ACold(
    __ubuf__ float* pF,
    uint32_t aCount)
{
    const uint32_t reps = (aCount + 63U) >> 6U;
    const uint8_t reps8 = static_cast<uint8_t>(reps);
    AscendC::LocalTensor<float> ubQ(AscendC::TPosition::VECCALC, kP1A_GrpOut, 3072U);
    __ubuf__ float* pAtomF = pF + (kP1A_Atom >> 2U);
    __ubuf__ float* pQF    = pF + (kP1A_GrpOut >> 2U);

    set_vector_mask(~0ULL, ~0ULL);
    #pragma clang loop unroll(disable)
    for (uint32_t d = 0U; d < 3U; ++d) {
        const float L = pF[d * 4U];
        float invL = pF[16U + d * 4U];
        const DfPair sl = DfSplit(L);
        float negHi = -sl.hi;
        float negLo = -sl.lo;
        __ubuf__ float* pDst = pAtomF + d * 3072U;
        vmuls(pQF, pDst, invL, reps8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        VecCastF2F(ubQ, ubQ, AscendC::RoundMode::CAST_FLOOR, reps);
        pipe_barrier(PIPE_V);
        vaxpy(pDst, pQF, negHi, reps8, 1U, 1U, 8U, 8U);
        if (sl.lo != 0.0f) {
            pipe_barrier(PIPE_V);
            vaxpy(pDst, pQF, negLo, reps8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        float zeroF = 0.0f;
        vmaxs(pDst, pDst, zeroF, reps8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

// Returns aligned candidate count cCap (64..512), or 0 on empty/overflow (4 args -> zero stack)
static __aicore__ __attribute__((noinline, minsize)) uint32_t LoadOvCandWindow(
    __ubuf__ int32_t* pI,
    GM_ADDR idxBAddr,
    GM_ADDR distBAddr,
    uint32_t winPack)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const OvGridMeta g = ReadOvGridMeta(pU);
    const OvWinRange w = DecodeOvWinRange(winPack);
    __gm__ const int32_t* gmCellHead = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + g.offCellHead;
    const uint32_t cN = CountOvCandWindow(gmCellHead, g, w);
    if (cN == 0U || cN > 512U) {
        return 0U;
    }
    const uint32_t cCap = (cN + 63U) & ~63U;
    const uint8_t cReps8 = static_cast<uint8_t>(cCap >> 6U);
    set_vector_mask(~0ULL, ~0ULL);
    float zeroOvF = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t a = 0U; a < 3U; ++a) {
        vector_dup(pF + (kOvX >> 2U) + a * 512U, zeroOvF, cReps8, 1U, 1U, 8U, 0U);
    }
    vector_dup(pI + (kOvJ >> 2U), int32_t(-1), cReps8, 1U, 1U, 8U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    set_mov_pad_val(static_cast<uint64_t>(0xFFFFFFFFU));
    CopyOvCandWindow(pI, idxBAddr, distBAddr, gmCellHead, g, w);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    // kOvMaskC = (candJ >= 0): int32(-1) + 0x4B000000 = 8388607.5f < 8388608.0f
    set_vector_mask(~0ULL, ~0ULL);
    float candMinKeyF = 8388607.5f;
    vadds(pI + (kOvT0 >> 2U), pI + (kOvJ >> 2U), int32_t(0x4B000000), cReps8, 1U, 1U, 8U, 8U);
    vector_dup(pF + (kOvSum >> 2U), candMinKeyF, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vcmpv_gt(reinterpret_cast<__ubuf__ uint8_t*>(pI) + kOvMaskC,
             pF + (kOvT0 >> 2U), pF + (kOvSum >> 2U), cReps8, 1U, 1U, 1U, 8U, 8U, 0U);
    pipe_barrier(PIPE_V);
    return cCap;
}

static __aicore__ inline int32_t ResolveOvQueryCellZ(
    __ubuf__ const float* pF, __gm__ const int32_t* gmCellHead, uint32_t myColHeadOff,
    int32_t gz, bool actUseGmOrig, uint32_t qPos, float qz)
{
    if (actUseGmOrig) {
        int32_t lo = 0, hi = gz;
        #pragma clang loop unroll(disable)
        while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (static_cast<uint32_t>(gmCellHead[myColHeadOff + static_cast<uint32_t>(mid)]) <= qPos) lo = mid;
            else hi = mid;
        }
        return lo;
    }
    float fz = qz * pF[24];
    int32_t fl = static_cast<int32_t>(fz);
    if (fz < static_cast<float>(fl)) --fl;
    fz -= static_cast<float>(fl);
    int32_t czQ = static_cast<int32_t>(fz * pF[62U]);
    if (czQ < 0) return 0;
    if (czQ >= gz) return gz - 1;
    return czQ;
}

static __aicore__ inline uint32_t PackOvZWindow(int32_t czQ, int32_t gz)
{
    int32_t qLoB = 0, qLoE = gz, qHiB = 0, qHiE = 0;
    if (gz > 3) {
        if (czQ == 0) { qLoB = 0; qLoE = 2; qHiB = gz - 1; qHiE = gz; }
        else if (czQ == gz - 1) { qLoB = 0; qLoE = 1; qHiB = gz - 2; qHiE = gz; }
        else { qLoB = czQ - 1; qLoE = czQ + 2; }
    }
    return (static_cast<uint32_t>(qLoB) & 0x3FU)
         | ((static_cast<uint32_t>(qLoE) & 0x3FU) << 6U)
         | ((static_cast<uint32_t>(qHiB) & 0x3FU) << 12U)
         | ((static_cast<uint32_t>(qHiE) & 0x3FU) << 18U);
}

static __aicore__ inline void ComputeOvAxisD2(
    __ubuf__ float* pF, uint32_t a, float qW, uint8_t cReps8)
{
    const float boxL = pF[a * 4U];
    float invL = pF[16U + a * 4U];
    float negL = -boxL;
    float oneF = 1.0f;
    if (qW < 0.0f || qW >= boxL) {
        const float f = qW * invL;
        int32_t fl = static_cast<int32_t>(f);
        if (f < static_cast<float>(fl)) --fl;
        const DfPair sl = DfSplit(boxL);
        const float qf = static_cast<float>(fl);
        qW = (qW - qf * sl.hi) - qf * sl.lo;
        if (qW < 0.0f) qW = 0.0f;
    }
    const bool hiA = (qW >= 0.5f * boxL);
    float negQ = -qW;
    float negQAdj = hiA ? (boxL - qW) : negQ;
    __ubuf__ float* pOvA = pF + (kOvX >> 2U) + a * 512U;
    __ubuf__ float* pT0 = pF + (kOvT0 >> 2U);
    __ubuf__ float* pT1 = pF + (kOvT1 >> 2U);
    __ubuf__ float* pD2 = pF + (kOvD2 >> 2U);
    vadds(pT0, pOvA, negQ, cReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmuls(pT1, pT0, invL, cReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(pT1, pT1, cReps8, 1U, 1U, 8U, 8U);
    if (hiA) { pipe_barrier(PIPE_V); vadds(pT1, pT1, oneF, cReps8, 1U, 1U, 8U, 8U); }
    pipe_barrier(PIPE_V);
    vmuls(pT0, pT1, negL, cReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(pT0, pOvA, pT0, cReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadds(pT0, pT0, negQAdj, cReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (a == 0U) vmul(pD2, pT0, pT0, cReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    else vmla(pD2, pT0, pT0, cReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void BuildOvMasks(
    __ubuf__ int32_t* pI, uint32_t origI, float rCutSqF, float nearTolSqF, uint8_t cReps8)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    float negRCutSqF = -rCutSqF;
    __ubuf__ uint8_t* pMAU8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + kOvMaskA;
    __ubuf__ uint8_t* pMBU8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + kOvMaskB;
    __ubuf__ uint16_t* pMA16 = reinterpret_cast<__ubuf__ uint16_t*>(pMAU8);
    __ubuf__ uint16_t* pMB16 = reinterpret_cast<__ubuf__ uint16_t*>(pMBU8);
    __ubuf__ uint16_t* pMC16 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(pI) + kOvMaskC);
    vcmpvs_lt(pMAU8, pF + (kOvD2 >> 2U), rCutSqF, cReps8, 1U, 1U, 8U, 8U);
    vadds(pI + (kOvT0 >> 2U), pI + (kOvJ >> 2U), int32_t(0x4B000000), cReps8, 1U, 1U, 8U, 8U);
    vadds(pF + (kOvT1 >> 2U), pF + (kOvD2 >> 2U), negRCutSqF, cReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    float origKeyF = __builtin_bit_cast(float, static_cast<int32_t>(origI) + int32_t(0x4B000000));
    vector_dup(pF + (kOvSum >> 2U), origKeyF, 1U, 1U, 1U, 8U, 0U);
    vabs(pF + (kOvT1 >> 2U), pF + (kOvT1 >> 2U), cReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpv_ne(pMBU8, pF + (kOvT0 >> 2U), pF + (kOvSum >> 2U), cReps8, 1U, 1U, 1U, 8U, 8U, 0U); pipe_barrier(PIPE_V);
    vand(pMA16, pMA16, pMC16, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(pMA16, pMA16, pMB16, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(pMB16, pMB16, pMC16, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(pI + (kOvT0 >> 2U)), pF + (kOvT1 >> 2U), nearTolSqF, cReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vand(pMB16, pMB16, reinterpret_cast<__ubuf__ uint16_t*>(pI + (kOvT0 >> 2U)), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void BuildOvMasksAndSort(
    __ubuf__ int32_t* pI, uint32_t origI, float rCutSqF, float nearTolSqF, uint32_t cCap)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint8_t cReps8 = static_cast<uint8_t>(cCap >> 6U);
    float neg1F = -1.0f;
    __ubuf__ uint8_t* pMAU8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + kOvMaskA;
    BuildOvMasks(pI, origI, rCutSqF, nearTolSqF, cReps8);
    vmuls(pF + (kOvD2 >> 2U), pF + (kOvD2 >> 2U), neg1F, cReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_cmpmask(pF + ((kCoarseMask + 512U) >> 2U));
    vsel(pF + (kOvD2 >> 2U), pF + (kOvD2 >> 2U), pMAU8, cReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(pF + ((kCoarseMask + 544U) >> 2U));
    vsel(pF + (kOvT1 >> 2U), pF + (kOvJ >> 2U), pMAU8, cReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(pF + ((kCoarseMask + 576U) >> 2U));
    vsel(pF + (kOvT0 >> 2U), pF + ((kCoarseMask + 256U) >> 2U), pMAU8, cReps8, 1U, 1U, 1U, 8U, 0U, 8U, 1U);
    pipe_barrier(PIPE_V);
    vcadd(pF + (kOvSum >> 2U), pF + (kOvT0 >> 2U), cReps8, 1U, 1U, 8U, 0);
    const uint32_t finalProp = SortRowCell(pF, kOvD2, kOvT1, kOvPropA, kOvPropB, cCap);
    __ubuf__ uint32_t* pFinU = pU + (finalProp >> 2U);
    set_vector_mask(~0ULL, ~0ULL);
    vreducev2(pU + (kOvD2 >> 2U), pFinU, pFinU, static_cast<uint8_t>(cCap >> 5U), 1U, 1U, 8U, 0U);
    vreducev2(pU + (kOvT1 >> 2U), pFinU, pFinU, static_cast<uint8_t>(cCap >> 5U), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    const uint8_t sqReps8 = (cCap <= 64U) ? 1U : 2U;
    vmuls(pF + (kOvD2 >> 2U), pF + (kOvD2 >> 2U), neg1F, sqReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsqrt(pF + (kOvD2 >> 2U), pF + (kOvD2 >> 2U), sqReps8, 1U, 1U, 8U, 8U);
}

static __aicore__ inline bool HarvestOvRow(
    __ubuf__ int32_t* pI, uint32_t actBuf, uint32_t q, uint32_t K, uint32_t cReps, float tieTol)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint64_t* pMB64 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(pI) + kOvMaskB);
    __ubuf__ float* pOvSumF = pF + (kOvSum >> 2U);
    __ubuf__ float* pOvD2F = pF + (kOvD2 >> 2U);
    __ubuf__ int32_t* pOvT1I = pI + (kOvT1 >> 2U);
    uint64_t nearAny = 0ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < cReps; ++r) { nearAny |= pMB64[r]; }
    if (__builtin_expect(nearAny != 0ULL, 0)) return false;
    float sumCntF = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < cReps; ++r) { sumCntF += pOvSumF[r]; }
    const uint32_t validCnt = static_cast<uint32_t>(static_cast<int32_t>(sumCntF + 0.5f));
    const uint32_t take = (validCnt < K) ? validCnt : K;
    const uint32_t chkLim = (validCnt > K) ? K : ((validCnt > 0U) ? (validCnt - 1U) : 0U);
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < chkLim; ++t) {
        if ((pOvD2F[t + 1U] - pOvD2F[t]) < tieTol) return false;
    }
    constexpr float kPosInf = __builtin_inff();
    __ubuf__ int32_t* pActJB = pI + (((actBuf == 0U) ? kP2PackJ0 : kP2PackJ1) >> 2U);
    __ubuf__ float* pActDBF = pF + (((actBuf == 0U) ? kP2PackD0 : kP2PackD1) >> 2U);
    __ubuf__ int32_t* pActNB = pI + (((actBuf == 0U) ? kP2PackN0 : kP2PackN1) >> 2U);
    pActNB[q * 8U] = static_cast<int32_t>(take);
    const uint32_t qDstOff = q * K;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < K; ++t) {
        pActJB[qDstOff + t] = (t < take) ? pOvT1I[t] : -1;
        pActDBF[qDstOff + t] = (t < take) ? pOvD2F[t] : kPosInf;
    }
    return true;
}

static __aicore__ inline uint32_t CommitOvFallbackMask(__ubuf__ uint32_t* pU, uint32_t fallbackMask)
{
    __ubuf__ uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    uint32_t exWorkCnt = pU[98];
    #pragma clang loop unroll(disable)
    while (fallbackMask != 0U) {
        const uint32_t q = static_cast<uint32_t>(__builtin_ctz(fallbackMask));
        fallbackMask &= (fallbackMask - 1U);
        pPackU[256U + exWorkCnt * 2U + 0U] = q;
        pPackU[256U + exWorkCnt * 2U + 1U] = 2U;
        ++exWorkCnt;
    }
    return exWorkCnt;
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
