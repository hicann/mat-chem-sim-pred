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

__attribute__((noinline)) __aicore__ inline void Stage2SlowVecPackK(
    uint32_t ringI, uint32_t ringD, int32_t qb, int32_t K)
{
    using namespace s2_ub;
    PackBatched32ToK(ringI, ringD, S_IDX, S_D2, qb, K);
}

__attribute__((noinline)) __aicore__ inline void Stage2SlowKPack(
    uint32_t ringI, uint32_t ringD, uint32_t ringN, int32_t qb, int32_t K, int32_t doVsel)
{
    using namespace s2_ub;
    if (doVsel != 0) {
        uint8_t pReps = static_cast<uint8_t>((qb * 32 + 63) >> 6);
        vsel(UbF32(T0), UbF32(T0), UbF32(POSINF), pReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
        vsel(UbF32(T1), UbF32(T1), UbF32(NEG1), pReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
        pipe_barrier(PIPE_V);
    }
    const __ubuf__ int32_t* pNR = UbI32(ringN);
    for (int32_t q = 0; q < qb; ++q) {
        WriteRowNoVS(UbF32(ringD) + q * K, UbI32(ringI) + q * K,
                     T0 + static_cast<uint32_t>(q) * 128u,
                     T1 + static_cast<uint32_t>(q) * 128u,
                     pNR[q * 8], K);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
}

struct S2Mte3SlowArgs {
    GM_ADDR idxGm;
    GM_ADDR distGm;
    GM_ADDR numGm;
    int64_t idxBatchByte, distBatchByte, numBatchByte;
    uint32_t rI, rD, rN, rowBytes;
    uint16_t rowBlk;
    int32_t fastOutAlign, qb, K;
};

__attribute__((noinline)) __aicore__ inline void Stage2SlowMte3(
    S2Mte3SlowArgs& a, const __ubuf__ int32_t* pQI)
{
    for (int32_t q = 0; q < a.qb; ++q) {
        int32_t oid = pQI[q];
        int64_t gSlot = static_cast<int64_t>(oid) * a.K * 4LL;
        uint32_t uSlot = static_cast<uint32_t>(q * a.K) * 4u;
        if (a.fastOutAlign != 0) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(a.idxGm) + a.idxBatchByte + gSlot),
                            reinterpret_cast<__ubuf__ void*>(a.rI + uSlot), 0, 1, a.rowBlk, 0, 0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(a.distGm) + a.distBatchByte + gSlot),
                            reinterpret_cast<__ubuf__ void*>(a.rD + uSlot), 0, 1, a.rowBlk, 0, 0);
        } else {
            CopyUbToGmBytes(a.idxGm, a.idxBatchByte + gSlot, a.rI + uSlot, a.rowBytes);
            CopyUbToGmBytes(a.distGm, a.distBatchByte + gSlot, a.rD + uSlot, a.rowBytes);
        }
        CopyUbToGmBytes(a.numGm, a.numBatchByte + static_cast<int64_t>(oid) * 4LL,
                        a.rN + static_cast<uint32_t>(q) * 32u, 4u);
    }
}

struct S2ColdFallbackArgs {
    GM_ADDR posGm;
    GM_ADDR idxGm;
    GM_ADDR distGm;
    GM_ADDR numGm;
    int64_t posBatchByte, idxBatchByte, distBatchByte, numBatchByte;
    uint32_t rowBytes;
    int32_t ns[3];
    int32_t cellStride, cx, cy, cz, qStart, qCnt, qb, cPad, K;
    float epsCut, epsTie;
    const __ubuf__ float* pQX;
    const __ubuf__ float* pQY;
    const __ubuf__ float* pQZ;
    const __ubuf__ int32_t* pQI;
};

static __aicore__ __attribute__((always_inline)) inline void Stage2DrainRings(bool* ringBusy)
{
    for (int32_t s = 0; s < 2; ++s) {
        if (!ringBusy[s]) continue;
        if (s == 0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID4); WaitFlag<HardEvent::MTE3_S>(EVENT_ID4); }
        else { WaitFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5); }
        ringBusy[s] = false;
    }
}

static __aicore__ __attribute__((always_inline)) inline void Stage2ResetSortOutState(int32_t K)
{
    using namespace s2_ub;
    vector_dup(UbU32(SORT_B), 1024u, 8, 1, 1, 8, 8);
    if (K == 64 || K == 128) {
        vector_dup(UbI32(OUT_I0), -1, 32, 1, 1, 8, 8);
        vector_dup(UbF32(OUT_D0), PosInfF(), 32, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

__attribute__((noinline)) __aicore__ inline void Stage2FlushPendMte3Cold(
    S2Mte3SlowArgs& ma, const __ubuf__ int32_t* qiP, int32_t pendSlot, bool* ringBusy)
{
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    Stage2SlowMte3(ma, qiP);
    if (pendSlot == 0) { SetFlag<HardEvent::MTE3_V>(EVENT_ID4); SetFlag<HardEvent::MTE3_S>(EVENT_ID4); }
    else { SetFlag<HardEvent::MTE3_V>(EVENT_ID5); SetFlag<HardEvent::MTE3_S>(EVENT_ID5); }
    ringBusy[pendSlot] = true;
}

__attribute__((noinline)) __aicore__ inline void Stage2HandleBigSlabCold(
    FastBox& fb, const S2PencilCtx& pc, S2ColdFallbackArgs& ca, bool* ringBusy)
{
    Stage2DrainRings(ringBusy);
    Stage2BigSlabHandler(fb, ca.posGm, ca.idxGm, ca.distGm, ca.numGm,
                         ca.posBatchByte, ca.idxBatchByte, ca.distBatchByte, ca.numBatchByte,
                         ca.qb, ca.cPad, ca.K, ca.rowBytes,
                         ca.pQX, ca.pQY, ca.pQZ, ca.pQI,
                         pc.qShiftX, pc.qShiftY, ca.epsCut, ca.epsTie);
    Stage2ResetSortOutState(ca.K);
}

__attribute__((noinline)) __aicore__ inline void Stage2HandleGenCellCold(
    FastBox& fb, const T2WsLayout& ws, const S2PencilCtx& pc, S2ColdFallbackArgs& ca, bool* ringBusy)
{
    using namespace s2_ub;
    Stage2DrainRings(ringBusy);
    Stage2GeneralCellFallback(fb, ws, ca.posGm, ca.idxGm, ca.distGm, ca.numGm,
                              ca.posBatchByte, ca.idxBatchByte, ca.distBatchByte, ca.numBatchByte,
                              ca.ns, ca.cellStride, ca.cx, ca.cy, ca.cz, ca.qStart, ca.qCnt, ca.K,
                              (pc.usedSlide != 0) ? false : (pc.pencilCached != 0),
                              pc.fastShiftEligible != 0, pc.selfP, pc.pBaseUb,
                              pc.qShiftX, pc.qShiftY);
    set_mask_norm();
    ResetMaskAll();
    set_cmpmask(UbU32(CMP_PTR));
    vector_dup(UbI32(CID + 1024u), -1, 1, 1, 1, 8, 8);
    Stage2ResetSortOutState(ca.K);
}

}  // namespace neighbor_v5
