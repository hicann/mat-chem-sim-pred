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

static __aicore__ __attribute__((always_inline)) inline void Stage1AZeroTailPid(
    int32_t myAtoms, int32_t pad64)
{
    using namespace s1a_ub;
    int32_t lastBlk = pad64 - 64;
    set_vector_mask(0ULL, (~0ULL) << static_cast<uint32_t>(myAtoms - lastBlk));
    vector_dup(UbI32(PID + static_cast<uint32_t>(lastBlk) * 4u), 0, 1, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1AFastLutScatter(
    int32_t a0, int32_t myAtoms, int32_t pad64, uint8_t reps)
{
    using namespace s1a_ub;
    set_mask_norm();
    if (pad64 > myAtoms) {
        Stage1AZeroTailPid(myAtoms, pad64);
        pipe_barrier(PIPE_V);
    }
    ResetMaskAll();
    vadd(UbI32(T0), UbI32(PID), UbI32(PID), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(T0), UbI32(T0), UbI32(T0), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(UbU32(T1), UbU32(T0), LUT, 8, reps);
    pipe_barrier(PIPE_V);
    vconv_s322f32(UbF32(T2), UbI32(T1), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(T2), UbF32(T2), -1.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = HardwareSortPairs(T2, IOTA, SORT_A, SORT_B, myAtoms);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(myAtoms * 2));
    vreducev2(UbU32(T0), UbU32(sortedOff), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(PID), UbU32(sortedOff), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    if (pad64 > myAtoms) {
        pipe_barrier(PIPE_V);
        Stage1AZeroTailPid(myAtoms, pad64);
    }
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vadd(UbI32(T2), UbI32(PID), UbI32(PID), reps, 1, 1, 1, 8, 8, 8);
    vadds(UbI32(OUT_ID), UbI32(PID), a0, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(T2), UbI32(T2), UbI32(T2), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(UbU32(OUT_X), UbU32(T2), X, 8, reps);
    vgather(UbU32(OUT_Y), UbU32(T2), Y, 8, reps);
    vgather(UbU32(OUT_Z), UbU32(T2), Z, 8, reps);
    vgather(UbU32(OUT_CID), UbU32(T2), CID, 8, reps);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1AFastLutFinish(
    const T2WsLayout& ws, int32_t myAtoms, uint8_t reps, int32_t tmpMyBase)
{
    using namespace s1a_ub;
    if (myAtoms > 1) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(myAtoms));
        vreducev2(UbU32(T1), UbU32(T0), UbU32(SHIFT1), 1, 1, 0, 8, 0);
        set_mask_norm();
        ResetMaskAll();
        pipe_barrier(PIPE_V);
        vsub(UbF32(T1), UbF32(T1), UbF32(T0), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_lt(UbU8(CMP0), UbF32(T1), -0.5f, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(myAtoms - 1));
        vreducev2(UbU32(T2), UbU32(IOTA), UbU32(CMP0), 1, 1, 0, 8, 0);
        vreducev2(UbU32(T1), UbU32(T0), UbU32(CMP0), 1, 1, 0, 8, 0);
        set_mask_norm();
        ResetMaskAll();
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    Stage1AWriteTmpToGm(ws, tmpMyBase, 0u, static_cast<uint32_t>((myAtoms + 7) & ~7) * 4u);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t nTrans = (myAtoms > 1) ? static_cast<int32_t>(get_rsvd_cnt()) : 0;
    __ubuf__ int32_t* bCntArr = UbI32(BCNT);
    __ubuf__ int32_t* bOffArr = UbI32(BOFF);
    const __ubuf__ int32_t* pPos = UbI32(T2);
    const __ubuf__ float* pKey = UbF32(T1);
    int32_t prevStart = 0;
    for (int32_t t = 0; t < nTrans; ++t) {
        int32_t bk = static_cast<int32_t>(-pKey[t] + 0.5f);
        int32_t endPos = pPos[t] + 1;
        bOffArr[bk] = tmpMyBase + prevStart;
        bCntArr[bk] = endPos - prevStart;
        prevStart = endPos;
    }
    int32_t bkLast = static_cast<int32_t>(-UbF32(T0)[myAtoms - 1] + 0.5f);
    bOffArr[bkLast] = tmpMyBase + prevStart;
    bCntArr[bkLast] = myAtoms - prevStart;
}

static __aicore__ __attribute__((always_inline)) inline void Stage1AFastScalarBucket(
    const BucketScheme& bs, const T2WsLayout& ws, int32_t a0, int32_t myAtoms,
    int32_t tmpMyBase, int32_t cores)
{
    using namespace s1a_ub;
    __ubuf__ int32_t* bCntArr = UbI32(BCNT);
    __ubuf__ int32_t* bOffArr = UbI32(BOFF);
    __ubuf__ int32_t* bCurArr = UbI32(BCUR);
    const __ubuf__ int32_t* pcid = UbI32(CID);
    __ubuf__ int32_t* pbk = UbI32(PID);
    for (int32_t k = 0; k < myAtoms; ++k) {
        int32_t bk = CellToBucket(bs, pcid[k]);
        pbk[k] = bk;
        ++bCntArr[bk];
    }
    int32_t run = 0;
    for (int32_t k = 0; k < cores; ++k) {
        bOffArr[k] = tmpMyBase + run;
        bCurArr[k] = run;
        run += bCntArr[k];
    }
    Stage1AScalarScatterAtoms(a0, myAtoms, bCurArr);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    Stage1AWriteTmpToGm(ws, tmpMyBase, 0u, static_cast<uint32_t>((run + 7) & ~7) * 4u);
}

static __aicore__ __attribute__((always_inline)) inline void Stage1AFastPath(
    const FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws,
    GM_ADDR posGm, int64_t posBatchByte, const T2StageParams& sp,
    int32_t tmpMyBase, bool useLut, bool& myInUnitBox)
{
    using namespace s1a_ub;
    CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(sp.a0) * 12LL,
                    RAW, static_cast<uint32_t>(sp.myAtoms) * 12u);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (int32_t k = 0; k < sp.coresPad; ++k) {
        UbI32(BCNT)[k] = 0; UbI32(BOFF)[k] = tmpMyBase; UbI32(BCUR)[k] = 0;
    }
    if (useLut) {
        Stage1ABuildPencilLut(bs, sp.ns, sp.cores);
        __ubuf__ uint64_t* pSh = UbU64(SHIFT1);
        pSh[0] = 0xFFFFFFFFFFFFFFFEULL;
        for (int32_t k = 1; k < 48; ++k) pSh[k] = 0xFFFFFFFFFFFFFFFFULL;
    }
    BuildStride3Masks(M0, M1, M2, sp.myAtoms);
    int32_t pad64 = (sp.myAtoms + 63) & ~63;
    uint8_t reps = static_cast<uint8_t>(pad64 >> 6);
    if (useLut) {
        set_mask_norm();
        ResetMaskAll();
        vector_dup(UbI32(M_EVEN), 0x55555555, 4, 1, 1, 8, 8);
        vector_dup(UbI32(M_ODD), static_cast<int32_t>(0xAAAAAAAAu), 4, 1, 1, 8, 8);
        BuildIotaI32AndF32(IOTA, 0xFFFFFFFFu, pad64);
    } else {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Deinterleave3F32(RAW, X, Y, Z, M0, M1, M2, sp.myAtoms);
    ComputeCellIdsFastPipeV(fb, sp.ns, sp.myAtoms, X, Y, Z, CID, PID,
                            T0, T1, T2, T3, CMP0, CMP1, myInUnitBox);
    if (useLut) {
        Stage1AFastLutScatter(sp.a0, sp.myAtoms, pad64, reps);
        Stage1AFastLutFinish(ws, sp.myAtoms, reps, tmpMyBase);
    } else {
        Stage1AFastScalarBucket(bs, ws, sp.a0, sp.myAtoms, tmpMyBase, sp.cores);
    }
}

__attribute__((noinline)) __aicore__ inline void Stage1AExecute(
    const FastBox& fb, const BucketScheme& bs, const T2WsLayout& ws,
    GM_ADDR posGm, int64_t posBatchByte, const T2StageParams& sp)
{
    using namespace s1a_ub;
    bool myInUnitBox = true;
    int32_t tmpMyBase = sp.a0 + sp.cid * sp.cores * 8;
    bool useLut = bs.byPencil && (sp.ns[0] * sp.ns[1] <= 4096);
    if (sp.myAtoms > 0 && sp.myAtoms <= MAX_A) {
        Stage1AFastPath(fb, bs, ws, posGm, posBatchByte, sp, tmpMyBase, useLut, myInUnitBox);
    } else {
        for (int32_t k = 0; k < sp.coresPad; ++k) {
            UbI32(BCNT)[k] = 0; UbI32(BOFF)[k] = tmpMyBase; UbI32(BCUR)[k] = 0;
        }
        if (sp.myAtoms > 0) {
            if (useLut) Stage1ABuildPencilLut(bs, sp.ns, sp.cores);
            BuildStride3Masks(M0, M1, M2, 2048);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Stage1ASlowFallback(fb, bs, ws, posGm, posBatchByte, sp.ns, sp.a0, sp.myAtoms,
                                tmpMyBase, sp.cores, useLut, myInUnitBox);
        }
    }
    for (int32_t k = 0; k < 8; ++k) UbI32(FLAG)[k] = myInUnitBox ? 1 : 0;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    CopyUbToGmBytes(ws.buildBase, ws.offChunkCnt + static_cast<int64_t>(sp.cid) * sp.coresPad * 4LL,
                    BCNT, static_cast<uint32_t>(sp.coresPad) * 4u);
    CopyUbToGmBytes(ws.buildBase, ws.offChunkOff + static_cast<int64_t>(sp.cid) * sp.coresPad * 4LL,
                    BOFF, static_cast<uint32_t>(sp.coresPad) * 4u);
    CopyUbToGmBytes(ws.compactBase, ws.offFlags + static_cast<int64_t>(sp.cid) * 32LL, FLAG, 32u);
}

}  // namespace neighbor_v5
