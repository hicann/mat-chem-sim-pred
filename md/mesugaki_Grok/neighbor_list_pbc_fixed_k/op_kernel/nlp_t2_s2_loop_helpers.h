/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace neighbor_v5 {

struct S2LoopArgs {
    GM_ADDR posGm;
    GM_ADDR idxGm;
    GM_ADDR distGm;
    GM_ADDR numGm;
    int64_t posBatchByte, idxBatchByte, distBatchByte, numBatchByte;
    int32_t n0, n1, n2, dxLim, dyLim, cellStride, cores, K;
    int32_t scanStart, scanEnd, cyclicPencils, fastShiftEligible, vecPackK;
    float rc;
};

struct S2LoopRt {
    uint32_t ringI[2];
    uint32_t ringD[2];
    uint32_t numRing[2];
    uint32_t gmAddr[2];
    bool ringBusy[2];
    int32_t ringSlot;
    bool pendMte3;
    int32_t pendSlot;
    int32_t pendQb;
    const __ubuf__ int32_t* pendQiP;
    uint32_t rowBytes;
    int64_t rowStrideB;
    bool fastOutAlign;
    uint16_t rowBlk;
    __gm__ uint8_t* idxBasePtr;
    __gm__ uint8_t* distBasePtr;
    __gm__ uint8_t* numBasePtr;
    int32_t maxSlabQ;
    float epsCut;
    float epsTie;
    bool cyclicPencils;
    bool fastShiftEligible;
    bool vecPackK;
};

static __aicore__ __attribute__((always_inline)) inline void Stage2InitLoopRt(
    const FastBox& fb, const S2LoopArgs& la, S2LoopRt& rt)
{
    using namespace s2_ub;
    rt.ringI[0] = OUT_I0; rt.ringI[1] = OUT_I1;
    rt.ringD[0] = OUT_D0; rt.ringD[1] = OUT_D1;
    rt.numRing[0] = NUM_RING0; rt.numRing[1] = NUM_RING1;
    rt.gmAddr[0] = GATHER_M; rt.gmAddr[1] = GATHER_MW;
    rt.ringBusy[0] = false; rt.ringBusy[1] = false;
    rt.ringSlot = 0; rt.pendMte3 = false; rt.pendSlot = 0; rt.pendQb = 0; rt.pendQiP = nullptr;
    rt.cyclicPencils = (la.cyclicPencils != 0);
    rt.fastShiftEligible = (la.fastShiftEligible != 0);
    rt.vecPackK = (la.vecPackK != 0);
    rt.rowBytes = static_cast<uint32_t>(la.K) * 4u;
    rt.rowStrideB = static_cast<int64_t>(la.K) * 4LL;
    rt.fastOutAlign = (((reinterpret_cast<uint64_t>(la.idxGm) | reinterpret_cast<uint64_t>(la.distGm)) & 31ULL) == 0ULL) &&
        ((rt.rowBytes & 31u) == 0u);
    rt.rowBlk = static_cast<uint16_t>(rt.rowBytes >> 5);
    rt.idxBasePtr = reinterpret_cast<__gm__ uint8_t*>(la.idxGm) + la.idxBatchByte;
    rt.distBasePtr = reinterpret_cast<__gm__ uint8_t*>(la.distGm) + la.distBatchByte;
    rt.numBasePtr = reinterpret_cast<__gm__ uint8_t*>(la.numGm) + la.numBatchByte;
    rt.maxSlabQ = 4096 / (la.K * 4);
    if (rt.maxSlabQ > 16) rt.maxSlabQ = 16;
    if (rt.maxSlabQ < 1) rt.maxSlabQ = 1;
    rt.epsCut = (fb.isOrtho && rt.fastShiftEligible)
        ? (la.rc * 1e-5f + 1e-5f) : (la.rc * 5e-5f + fb.maxL * 1e-6f + 1e-5f);
    rt.epsTie = (fb.isOrtho && rt.fastShiftEligible)
        ? (la.rc * 3e-7f + 3e-7f)
        : (fb.isOrtho ? (la.rc * 4e-7f + fb.maxL * 1e-8f + 5e-7f) : (la.rc * 2e-6f + fb.maxL * 5e-7f + 2e-6f));
}

static __aicore__ __attribute__((always_inline)) inline void Stage2CopyRowAlignedFast(
    const S2LoopRt& rt, int32_t oid, uint32_t pI, uint32_t pD, uint32_t pN, uint32_t uOff, uint32_t nOff)
{
    int64_t gSlot = static_cast<int64_t>(oid) * rt.rowStrideB;
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rt.idxBasePtr + gSlot),
                    reinterpret_cast<__ubuf__ void*>(pI + uOff), 0, 1, rt.rowBlk, 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rt.distBasePtr + gSlot),
                    reinterpret_cast<__ubuf__ void*>(pD + uOff), 0, 1, rt.rowBlk, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(rt.numBasePtr + static_cast<int64_t>(oid) * 4LL),
                              UbI32(pN + nOff), 0, 1, 4u, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2FlushPendMte3Fast(
    const S2LoopArgs& la, S2LoopRt& rt)
{
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    uint32_t pI = rt.ringI[rt.pendSlot], pD = rt.ringD[rt.pendSlot], pN = rt.numRing[rt.pendSlot];
    if (rt.fastOutAlign) {
        int32_t qm = 0;
#pragma clang loop unroll(disable)
        for (; qm + 3 < rt.pendQb; qm += 4) {
            uint32_t u0 = static_cast<uint32_t>(qm) * rt.rowBytes;
            uint32_t n0u = static_cast<uint32_t>(qm) * 32u;
            Stage2CopyRowAlignedFast(rt, rt.pendQiP[qm], pI, pD, pN, u0, n0u);
            Stage2CopyRowAlignedFast(rt, rt.pendQiP[qm + 1], pI, pD, pN, u0 + rt.rowBytes, n0u + 32u);
            Stage2CopyRowAlignedFast(rt, rt.pendQiP[qm + 2], pI, pD, pN, u0 + rt.rowBytes * 2u, n0u + 64u);
            Stage2CopyRowAlignedFast(rt, rt.pendQiP[qm + 3], pI, pD, pN, u0 + rt.rowBytes * 3u, n0u + 96u);
        }
#pragma clang loop unroll(disable)
        for (; qm < rt.pendQb; ++qm) {
            Stage2CopyRowAlignedFast(rt, rt.pendQiP[qm], pI, pD, pN,
                                     static_cast<uint32_t>(qm) * rt.rowBytes, static_cast<uint32_t>(qm) * 32u);
        }
    } else {
        S2Mte3SlowArgs ma = {
            la.idxGm, la.distGm, la.numGm, la.idxBatchByte, la.distBatchByte, la.numBatchByte,
            pI, pD, pN, rt.rowBytes, rt.rowBlk, 0, rt.pendQb, la.K
        };
        Stage2SlowMte3(ma, rt.pendQiP);
    }
    if (rt.pendSlot == 0) { SetFlag<HardEvent::MTE3_V>(EVENT_ID4); SetFlag<HardEvent::MTE3_S>(EVENT_ID4); }
    else { SetFlag<HardEvent::MTE3_V>(EVENT_ID5); SetFlag<HardEvent::MTE3_S>(EVENT_ID5); }
    rt.ringBusy[rt.pendSlot] = true;
    rt.pendMte3 = false;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2EvalBatchD2(
    const __ubuf__ float* qxP, const __ubuf__ float* qyP, const __ubuf__ float* qzP,
    float qShiftZ, int32_t qb, uint32_t cPadB, uint8_t cReps, uint8_t totReps)
{
    using namespace s2_ub;
    set_mask_norm();
    ResetMaskAll();
    int32_t q = 0;
#pragma clang loop unroll(disable)
    for (; q + 3 < qb; q += 4) {
        uint32_t qOff = static_cast<uint32_t>(q) * cPadB;
        vadds(UbF32(DX + qOff), UbF32(CX), -qxP[q], cReps, 1, 1, 8, 8);
        vadds(UbF32(DY + qOff), UbF32(CY), -qyP[q], cReps, 1, 1, 8, 8);
        vadds(UbF32(DZ + qOff), UbF32(CZ), qShiftZ - qzP[q], cReps, 1, 1, 8, 8);
        qOff += cPadB;
        vadds(UbF32(DX + qOff), UbF32(CX), -qxP[q + 1], cReps, 1, 1, 8, 8);
        vadds(UbF32(DY + qOff), UbF32(CY), -qyP[q + 1], cReps, 1, 1, 8, 8);
        vadds(UbF32(DZ + qOff), UbF32(CZ), qShiftZ - qzP[q + 1], cReps, 1, 1, 8, 8);
        qOff += cPadB;
        vadds(UbF32(DX + qOff), UbF32(CX), -qxP[q + 2], cReps, 1, 1, 8, 8);
        vadds(UbF32(DY + qOff), UbF32(CY), -qyP[q + 2], cReps, 1, 1, 8, 8);
        vadds(UbF32(DZ + qOff), UbF32(CZ), qShiftZ - qzP[q + 2], cReps, 1, 1, 8, 8);
        qOff += cPadB;
        vadds(UbF32(DX + qOff), UbF32(CX), -qxP[q + 3], cReps, 1, 1, 8, 8);
        vadds(UbF32(DY + qOff), UbF32(CY), -qyP[q + 3], cReps, 1, 1, 8, 8);
        vadds(UbF32(DZ + qOff), UbF32(CZ), qShiftZ - qzP[q + 3], cReps, 1, 1, 8, 8);
    }
#pragma clang loop unroll(disable)
    for (; q < qb; ++q) {
        uint32_t qOff = static_cast<uint32_t>(q) * cPadB;
        vadds(UbF32(DX + qOff), UbF32(CX), -qxP[q], cReps, 1, 1, 8, 8);
        vadds(UbF32(DY + qOff), UbF32(CY), -qyP[q], cReps, 1, 1, 8, 8);
        vadds(UbF32(DZ + qOff), UbF32(CZ), qShiftZ - qzP[q], cReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmul(UbF32(D2), UbF32(DX), UbF32(DX), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(D2), UbF32(DY), UbF32(DY), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(D2), UbF32(DZ), UbF32(DZ), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ReduceSurvRow(
    uint32_t dOff, uint32_t mOff, uint32_t oOff)
{
    using namespace s2_ub;
    vreducev2(UbU32(S_D2 + oOff), UbU32(dOff), UbU32(mOff), 1, 1, 0, 8, 0);
    vreducev2(UbU32(S_IDX + oOff), UbU32(LOC_BYTE), UbU32(mOff), 1, 1, 0, 8, 0);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ReduceBatchSurv(
    const FastBox& fb, int32_t qb, int32_t mCand, int32_t cPad, uint32_t cPadB,
    uint8_t cReps, uint8_t totReps, uint8_t pReps, int32_t selfBase, int32_t qBase)
{
    using namespace s2_ub;
    float rcG2 = fb.rcGuard2;
    if (cPad == 256) {
        vcmpvs_lt(UbU8(CMP_SURV), UbF32(D2), rcG2, totReps, 1, 1, 8, 8);
    } else {
#pragma clang loop unroll(disable)
        for (int32_t qq = 0; qq < qb; ++qq) {
            vcmpvs_lt(UbU8(CMP_SURV + static_cast<uint32_t>(qq) * 32u),
                      UbF32(D2 + static_cast<uint32_t>(qq) * cPadB), rcG2, cReps, 1, 1, 8, 8);
        }
    }
    vector_dup(UbF32(S_D2), PosInfF(), pReps, 1, 1, 8, 8);
    vector_dup(UbU32(S_IDX), 1024u, pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint8_t nbReps = static_cast<uint8_t>((qb + 7) >> 3);
    vand(UbU16(CMP_SURV), UbU16(CMP_SURV),
         UbU16(NOT_BIT + static_cast<uint32_t>(selfBase + qBase) * 32u), nbReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(mCand > 0 ? mCand : cPad));
    int32_t qr = 0;
#pragma clang loop unroll(disable)
    for (; qr + 3 < qb; qr += 4) {
        uint32_t d0 = D2 + static_cast<uint32_t>(qr) * cPadB;
        uint32_t m0 = CMP_SURV + static_cast<uint32_t>(qr) * 32u;
        uint32_t o0 = static_cast<uint32_t>(qr) * 128u;
        Stage2ReduceSurvRow(d0, m0, o0);
        Stage2ReduceSurvRow(d0 + cPadB, m0 + 32u, o0 + 128u);
        Stage2ReduceSurvRow(d0 + cPadB * 2u, m0 + 64u, o0 + 256u);
        Stage2ReduceSurvRow(d0 + cPadB * 3u, m0 + 96u, o0 + 384u);
    }
#pragma clang loop unroll(disable)
    for (; qr < qb; ++qr) {
        Stage2ReduceSurvRow(D2 + static_cast<uint32_t>(qr) * cPadB,
                            CMP_SURV + static_cast<uint32_t>(qr) * 32u, static_cast<uint32_t>(qr) * 128u);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2SortAndShiftBatch(
    float rc, int32_t qb, int32_t packR, uint8_t pReps)
{
    using namespace s2_ub;
    vsqrt(UbF32(T0), UbF32(S_D2), pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(T1), UbF32(T0), -1.0f, pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT_A), UbF32(T1), UbU32(S_IDX), qb);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(packR * 2));
    vreducev2(UbU32(T0), UbU32(SORT_A), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(SORT_B), UbU32(SORT_A), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vabs(UbF32(T0), UbF32(T0), pReps, 1, 1, 8, 8);
    vgather(UbU32(T1), UbU32(SORT_B), CID, 8, pReps);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP1), UbF32(T0), rc, pReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(CMP2), UbF32(T0), 3.4e38f, pReps, 1, 1, 8, 8);
    vadds(UbF32(T2), UbF32(T0), -rc, pReps, 1, 1, 8, 8);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(packR));
    vreducev2(UbU32(T3), UbU32(T0), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2MaskAndPackBatch(
    const S2LoopArgs& la, S2LoopRt& rt, int32_t qb, uint8_t pReps)
{
    using namespace s2_ub;
    if (rt.ringBusy[rt.ringSlot]) {
        if (rt.ringSlot == 0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID4); WaitFlag<HardEvent::MTE3_S>(EVENT_ID4); }
        else { WaitFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5); }
        rt.ringBusy[rt.ringSlot] = false;
    }
    vabs(UbF32(T2), UbF32(T2), pReps, 1, 1, 8, 8);
    vsub(UbF32(T3), UbF32(T3), UbF32(T0), pReps, 1, 1, 1, 8, 8, 8);
    vand(UbU16(CMP2), UbU16(CMP2), UbU16(MASK_BIT31), 1, 1, 1, 1, 8, 8, 8);
    if (rt.vecPackK) {
        vsel(UbF32(S_D2), UbF32(T0), UbF32(POSINF), pReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
        vsel(UbF32(S_IDX), UbF32(T1), UbF32(NEG1), pReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    }
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(T2), rt.epsCut, pReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(CMP_TIE), UbF32(T3), rt.epsTie, pReps, 1, 1, 8, 8);
    if (rt.vecPackK) {
        if (la.K == 64 || la.K == 128) {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            uint8_t dStr = (la.K == 64) ? 8 : 16;
            vadds(UbI32(rt.ringI[rt.ringSlot]), UbI32(S_IDX), 0, static_cast<uint8_t>(qb), 1, 1, dStr, 4);
            vadds(UbF32(rt.ringD[rt.ringSlot]), UbF32(S_D2), 0.0f, static_cast<uint8_t>(qb), 1, 1, dStr, 4);
            ResetMaskAll();
            pipe_barrier(PIPE_V);
        } else {
            Stage2SlowVecPackK(rt.ringI[rt.ringSlot], rt.ringD[rt.ringSlot], qb, la.K);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    } else {
        pipe_barrier(PIPE_V);
    }
    vand(UbU16(CMP_TIE), UbU16(CMP_TIE), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
    vor(UbU16(CMP_ANY), UbU16(CMP0), UbU16(CMP2), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP_ANY), UbU16(CMP_ANY), UbU16(CMP_TIE), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline uint64_t Stage2CountValidAndAny(
    const S2LoopRt& rt, int32_t qb, int32_t K)
{
    using namespace s2_ub;
    const __ubuf__ uint64_t* pVal64 = UbU64(CMP1);
    const __ubuf__ uint64_t* pAny64 = UbU64(CMP_ANY);
    __ubuf__ int32_t* pNR = UbI32(rt.numRing[rt.ringSlot]);
    uint64_t anyOr64 = 0ULL;
    int32_t qPairs = (qb + 1) >> 1;
    int32_t p = 0;
#pragma clang loop unroll(disable)
    for (; p + 1 < qPairs; p += 2) {
        uint64_t v0 = pVal64[p], a0 = pAny64[p];
        uint64_t v1 = pVal64[p + 1], a1 = pAny64[p + 1];
        anyOr64 |= a0;
        int32_t c00 = FastPop32(static_cast<uint32_t>(v0));
        int32_t c01 = FastPop32(static_cast<uint32_t>(v0 >> 32));
        int32_t c10 = FastPop32(static_cast<uint32_t>(v1));
        int32_t q0 = p * 2;
        pNR[q0 * 8] = c00 < K ? c00 : K;
        pNR[(q0 + 1) * 8] = c01 < K ? c01 : K;
        pNR[(q0 + 2) * 8] = c10 < K ? c10 : K;
        if (q0 + 3 < qb) {
            anyOr64 |= a1;
            int32_t c11 = FastPop32(static_cast<uint32_t>(v1 >> 32));
            pNR[(q0 + 3) * 8] = c11 < K ? c11 : K;
        } else {
            anyOr64 |= static_cast<uint32_t>(a1);
        }
    }
    if (p < qPairs) {
        uint64_t v64 = pVal64[p], a64 = pAny64[p];
        int32_t c0 = FastPop32(static_cast<uint32_t>(v64));
        int32_t q0 = p * 2;
        pNR[q0 * 8] = c0 < K ? c0 : K;
        if (q0 + 1 < qb) {
            anyOr64 |= a64;
            int32_t c1 = FastPop32(static_cast<uint32_t>(v64 >> 32));
            pNR[(q0 + 1) * 8] = c1 < K ? c1 : K;
        } else {
            anyOr64 |= static_cast<uint32_t>(a64);
        }
    }
    return anyOr64;
}

}  // namespace neighbor_v5
