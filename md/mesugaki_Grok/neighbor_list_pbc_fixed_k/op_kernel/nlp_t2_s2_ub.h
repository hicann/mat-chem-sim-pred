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

namespace s2_ub {
static constexpr uint32_t M_EVEN = 0x0200u;
static constexpr uint32_t M_ODD = 0x0600u;
static constexpr uint32_t SHIFT1 = 0x0A00u;
static constexpr uint32_t CMP_PTR = 0x0B00u;
static constexpr uint32_t POSINF = 0x0C00u;
static constexpr uint32_t NEG1 = 0x0D00u;
static constexpr uint32_t MASK_BIT31 = 0x0E00u;
static constexpr uint32_t GATHER_M = 0x0F00u;
static constexpr uint32_t GATHER_MW = 0x1000u;
static constexpr uint32_t CMP0 = 0x1100u;
static constexpr uint32_t CMP1 = 0x1200u;
static constexpr uint32_t CMP2 = 0x1300u;
static constexpr uint32_t CMP_TIE = 0x1400u;
static constexpr uint32_t CMP_SURV = 0x1500u;
static constexpr uint32_t TMP_POS = 0x1700u;
static constexpr uint32_t Z_TOT = 0x1900u;
static constexpr uint32_t META_CNT = 0x1D00u;
static constexpr uint32_t META_OFF = 0x1E00u;
static constexpr uint32_t META_FLG = 0x1F00u;
static constexpr uint32_t CX = 0x2000u;
static constexpr uint32_t CY = 0x2800u;
static constexpr uint32_t CZ = 0x3000u;
static constexpr uint32_t CID = 0x3800u;
static constexpr uint32_t NCX = 0x4000u;
static constexpr uint32_t NCY = 0x4800u;
static constexpr uint32_t NCZ = 0x5000u;
static constexpr uint32_t S_D2 = 0x5800u;
static constexpr uint32_t S_IDX = 0x6400u;
static constexpr uint32_t SORT_A = 0x7000u;
static constexpr uint32_t SORT_B = 0x8000u;
static constexpr uint32_t OUT_I0 = 0x9000u;
static constexpr uint32_t OUT_I1 = 0xA000u;
static constexpr uint32_t OUT_D0 = 0xB000u;
static constexpr uint32_t OUT_D1 = 0xC000u;
static constexpr uint32_t P_START = 0xD000u;
static constexpr uint32_t P_CNT = 0xF400u;
static constexpr uint32_t P_X = 0x11800u;
static constexpr uint32_t P_Y = 0x13800u;
static constexpr uint32_t P_Z = 0x15800u;
static constexpr uint32_t P_ID = 0x17800u;
static constexpr uint32_t NUM_ID = 0x19800u;
static constexpr uint32_t NUM_RING0 = 0x19800u;
static constexpr uint32_t NUM_RING1 = 0x19A00u;
static constexpr uint32_t NUM_TMP = 0x19C00u;
static constexpr uint32_t D2 = 0x1A000u;
static constexpr uint32_t DX = 0x20900u;
static constexpr uint32_t DY = 0x24900u;
static constexpr uint32_t DZ = 0x28900u;
static constexpr uint32_t NOT_BIT = 0x2C900u;
static constexpr uint32_t LOC_BYTE = 0x2EB00u;
static constexpr uint32_t COL_ZTOT = 0x2EF00u;
static constexpr uint32_t CMP_ANY = META_FLG;
static constexpr int32_t COL_CAP = 576;
static constexpr uint32_t T0 = 0x20900u;
static constexpr uint32_t T1 = 0x21200u;
static constexpr uint32_t T2 = 0x21A00u;
static constexpr uint32_t T3 = 0x22200u;
static constexpr uint32_t T2_SORT_A = 0x02000u;
static constexpr uint32_t T2_SORT_B = 0x09000u;
static constexpr uint32_t T2_OUT_ID = 0x10000u;
static constexpr uint32_t T2_OUT_VAL = 0x13800u;
static constexpr uint32_t T2_NEG_ID = 0x20800u;
static constexpr int32_t P_CAP = 2048;
static constexpr int32_t NUM_UB_CAP = 3584;
static constexpr uint32_t AO_OUT_NUM = P_START;
static constexpr uint32_t AO_Q_POS = P_CNT;
static constexpr uint32_t AO_OUT_IDX = P_X;
static constexpr uint32_t AO_OUT_DIST = NUM_ID;
static constexpr uint32_t FB_T0 = DX + 0x0000u;
static constexpr uint32_t FB_T1 = DX + 0x0800u;
static constexpr uint32_t FB_T2 = DX + 0x1000u;
static constexpr uint32_t FB_T3 = DX + 0x1800u;
static constexpr uint32_t FB_T4 = DX + 0x2000u;
static constexpr uint32_t FB_T5 = DX + 0x2800u;
static constexpr uint32_t FB_T6 = DX + 0x3000u;
static constexpr uint32_t FB_T7 = DX + 0x3800u;
static constexpr uint32_t FB_T8 = DY + 0x0000u;
static constexpr uint32_t FB_T9 = DY + 0x0800u;
static constexpr uint32_t FB_T10 = DY + 0x1000u;
static constexpr uint32_t FB_T11 = DY + 0x1800u;
static constexpr uint32_t FB_S_XJ = OUT_I0 + 0x0000u;
static constexpr uint32_t FB_S_YJ = OUT_I0 + 0x0800u;
static constexpr uint32_t FB_S_ZJ = OUT_I1 + 0x0000u;
static constexpr uint32_t FB_S_K0 = OUT_I1 + 0x0800u;
static constexpr uint32_t FB_S_K1 = OUT_D0 + 0x0000u;
static constexpr uint32_t FB_S_K2 = OUT_D0 + 0x0800u;
static constexpr uint32_t FB_F_XI = OUT_D1 + 0x0000u;
static constexpr uint32_t FB_F_YI = OUT_D1 + 0x0800u;
static constexpr uint32_t FB_F_ZI = NCX;
static constexpr uint32_t FB_RUN_D = NCY + 0x000u;
static constexpr uint32_t FB_RUN_I = NCY + 0x200u;
static constexpr uint32_t FB_CHK_D = NCY + 0x400u;
static constexpr uint32_t FB_CHK_I = NCY + 0x600u;
static constexpr uint32_t FB_MRG_D = NCZ + 0x000u;
static constexpr uint32_t FB_MRG_I = NCZ + 0x200u;
static_assert(COL_ZTOT + 3072u <= MAX_UB_BYTES, "Stage 2 UB overflow");
}  // namespace s2_ub

struct S2PencilCtx {
    int32_t n0, n1, n2;
    int32_t dxLim, dyLim, cellStride;
    int32_t fastShiftEligible;
    int32_t cx, cy;
    int32_t tot9, numNP, selfP;
    int32_t pencilCached, usedSlide, pencilUnshifted;
    int32_t slideValid, slideCx, slideCy;
    float qShiftX, qShiftY;
    int32_t colSlotMap[3];
    int32_t colGmStart[3][3];
    int32_t colAtomLen[3][3];
    int32_t colBaseUb[3][3];
    int32_t pBaseUb[9];
    int32_t pAtomLen[9];
    int32_t pGmStart[9];
    int32_t pDelta[9];
    int32_t pEndGm[9];
};

struct S2ZWrapOut {
    int32_t qStart, qCnt, mMain, mWrap, wrapOff, mCand, selfBase;
};

struct S2SlabPrep {
    bool valid;
    int32_t cz;
    int32_t slabEnd;
    int32_t qStart;
    int32_t qCnt;
    int32_t mCand;
    int32_t selfBase;
    int32_t gmSlot;
};

struct S2FixupParams {
    int32_t qb;
    int32_t K;
    int32_t vecPackK;
    int32_t ubPosExact;
    uint32_t ringI;
    uint32_t ringD;
    uint32_t ringN;
    float qShiftX;
    float qShiftY;
    float qShiftZ;
    const __ubuf__ float* pQX;
    const __ubuf__ float* pQY;
    const __ubuf__ float* pQZ;
    int32_t curQ;
    uint32_t curFm;
    uint32_t curTm;
    float oxi, oyi, ozi;
};

__aicore__ inline void MergeTopKScalar(
    __ubuf__ float* runDist, __ubuf__ int32_t* runIdx, int32_t& runTake,
    const __ubuf__ float* chunkDist, const __ubuf__ int32_t* chunkIdx, int32_t chunkTake,
    int32_t K, __ubuf__ float* tmpD, __ubuf__ int32_t* tmpI)
{
    if (chunkTake <= 0) return;
    if (runTake == 0) {
        int32_t t = chunkTake < K ? chunkTake : K;
        for (int32_t k = 0; k < t; ++k) { runDist[k] = chunkDist[k]; runIdx[k] = chunkIdx[k]; }
        runTake = t;
        return;
    }
    int32_t a = 0, b = 0, out = 0;
    while (out < K && (a < runTake || b < chunkTake)) {
        bool pickA = false;
        if (a < runTake && b < chunkTake) {
            float da = runDist[a], db = chunkDist[b];
            pickA = (da < db) || (da == db && runIdx[a] < chunkIdx[b]);
        } else if (a < runTake) {
            pickA = true;
        }
        if (pickA) { tmpD[out] = runDist[a]; tmpI[out] = runIdx[a]; ++a; }
        else { tmpD[out] = chunkDist[b]; tmpI[out] = chunkIdx[b]; ++b; }
        ++out;
    }
    for (int32_t k = 0; k < out; ++k) { runDist[k] = tmpD[k]; runIdx[k] = tmpI[k]; }
    runTake = out;
}

static __aicore__ __attribute__((always_inline)) inline void Stage2DetectCutAndTieMasks(
    uint32_t dOff, uint32_t t2Off, uint32_t t3Off, int32_t cnt,
    uint8_t sReps, uint8_t maskReps, float rc, float epsCut, float epsTie)
{
    using namespace s2_ub;
    vcmpvs_lt(UbU8(CMP1), UbF32(dOff), rc, sReps, 1, 1, 8, 8);
    vadds(UbF32(t2Off), UbF32(dOff), -rc, sReps, 1, 1, 8, 8);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(UbU32(t3Off), UbU32(dOff), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vabs(UbF32(t2Off), UbF32(t2Off), sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(CMP2), UbF32(t3Off), rc, sReps, 1, 1, 8, 8);
    vsub(UbF32(t3Off), UbF32(t3Off), UbF32(dOff), sReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(t2Off), epsCut, sReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(CMP_TIE), UbF32(t3Off), epsTie, sReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP_TIE), UbU16(CMP_TIE), UbU16(CMP1), maskReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP_TIE), UbU16(CMP_TIE), UbU16(CMP2), maskReps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void Stage2RefineCutTieWord(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    float oxi, float oyi, float ozi, float pinf,
    __ubuf__ float* sd, __ubuf__ int32_t* si, int32_t w, uint32_t rw, uint32_t rej)
{
    using namespace s2_ub;
    while (rw != 0u) {
        int32_t bit = __builtin_ctz(rw);
        rw &= (rw - 1u);
        int32_t k = (w << 5) + bit;
        int32_t j = si[k];
        CopyGmToUbBytes(posGm, posBatchByte + static_cast<int64_t>(j) * 12LL, TMP_POS, 12u);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        const __ubuf__ float* tp = UbF32(TMP_POS);
        float xj = tp[0], yj = tp[1], zj = tp[2];
        SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
        float exD = 0.0f;
        if (ExactPairFastRaw(fb, oxi, oyi, ozi, xj, yj, zj, sd[k], exD)) {
            sd[k] = exD;
        } else {
            sd[k] = pinf;
            si[k] = -1;
        }
    }
    while (rej != 0u) {
        int32_t bit = __builtin_ctz(rej);
        rej &= (rej - 1u);
        int32_t k = (w << 5) + bit;
        sd[k] = pinf;
        si[k] = -1;
    }
}

static __aicore__ __attribute__((always_inline)) inline int32_t Stage2ScanAndFixCutTies(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    float oxi, float oyi, float ozi, uint32_t dOff, uint32_t iOff, int32_t cnt)
{
    using namespace s2_ub;
    const __ubuf__ uint32_t* pValW = UbU32(CMP1);
    const __ubuf__ uint32_t* pCutW = UbU32(CMP0);
    const __ubuf__ uint32_t* pTieW = UbU32(CMP_TIE);
    int32_t words = (cnt + 31) >> 5;
    int32_t vCnt = 0;
    uint32_t anyFix = 0u;
    for (int32_t w = 0; w < words; ++w) {
        int32_t rem = cnt - (w << 5);
        uint32_t wm = (rem >= 32) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        uint32_t tm = (rem > 32) ? 0xFFFFFFFFu : ((rem > 1) ? ((1u << (rem - 1)) - 1u) : 0u);
        vCnt += __builtin_popcount(pValW[w] & wm);
        anyFix |= (pCutW[w] & wm) | (pTieW[w] & tm);
    }
    if (anyFix == 0u) return vCnt;
    __ubuf__ float* sd = UbF32(dOff);
    __ubuf__ int32_t* si = UbI32(iOff);
    float pinf = PosInfF();
    for (int32_t w = 0; w < words; ++w) {
        int32_t rem = cnt - (w << 5);
        uint32_t wm = (rem >= 32) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        uint32_t tm = (rem > 32) ? 0xFFFFFFFFu : ((rem > 1) ? ((1u << (rem - 1)) - 1u) : 0u);
        uint32_t tw = pTieW[w] & tm;
        uint32_t prevTie = (w > 0 && ((pTieW[w - 1] >> 31) & 1u) != 0u) ? 1u : 0u;
        uint32_t rw = ((pCutW[w] & wm) | tw | (tw << 1) | prevTie) & wm;
        uint32_t rej = (~pValW[w]) & (~rw) & wm;
        Stage2RefineCutTieWord(fb, posGm, posBatchByte, oxi, oyi, ozi, pinf, sd, si, w, rw, rej);
    }
    SortClusterInPlace(sd, si, 0, cnt - 1);
    vCnt = 0;
    while (vCnt < cnt && si[vCnt] >= 0) ++vCnt;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    return vCnt;
}

}  // namespace neighbor_v5
