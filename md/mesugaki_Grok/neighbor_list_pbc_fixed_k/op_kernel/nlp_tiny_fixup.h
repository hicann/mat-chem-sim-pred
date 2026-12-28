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

namespace tiny_ub {
static constexpr uint32_t BOX = 0x0000u;
static constexpr uint32_t M0 = 0x0200u;
static constexpr uint32_t M1 = 0x0240u;
static constexpr uint32_t M2 = 0x0280u;
static constexpr uint32_t SHIFT1 = 0x0300u;
static constexpr uint32_t CMP_PTR = 0x0400u;
static constexpr uint32_t NEGINF = 0x0500u;
static constexpr uint32_t NEG1 = 0x0600u;
static constexpr uint32_t J_64 = 0x0700u;
static constexpr uint32_t M_EVEN = 0x0800u;
static constexpr uint32_t M_ODD = 0x0900u;
static constexpr uint32_t BASE_MASK = 0x0A00u;
static constexpr uint32_t CMP0 = 0x0B00u;
static constexpr uint32_t CMP1 = 0x0C00u;
static constexpr uint32_t CMP_KEEP = 0x0D00u;
static constexpr uint32_t CMP_GUARD = 0x0E00u;
static constexpr uint32_t CMP_ALL = 0x0F00u;
static constexpr uint32_t RAW_POS = 0x1000u;
static constexpr uint32_t PX32 = 0x1200u;
static constexpr uint32_t PY32 = 0x1300u;
static constexpr uint32_t PZ32 = 0x1400u;
static constexpr uint32_t U0 = 0x1500u;
static constexpr uint32_t U1 = 0x1600u;
static constexpr uint32_t U2 = 0x1700u;
static constexpr uint32_t WM0 = 0x1800u;
static constexpr uint32_t WM1 = 0x1900u;
static constexpr uint32_t WM2 = 0x1A00u;
static constexpr uint32_t SH0 = 0x1B00u;
static constexpr uint32_t SH1 = 0x1C00u;
static constexpr uint32_t SH2 = 0x1D00u;
static constexpr uint32_t SL0 = 0x1E00u;
static constexpr uint32_t SL1 = 0x1F00u;
static constexpr uint32_t SL2 = 0x2000u;
static constexpr uint32_t XB = 0x2400u;
static constexpr uint32_t YB = 0x2800u;
static constexpr uint32_t ZB = 0x2C00u;
static constexpr uint32_t UB0 = 0x3000u;
static constexpr uint32_t UB1 = 0x3400u;
static constexpr uint32_t UB2 = 0x3800u;
static constexpr uint32_t J_ALL = 0x4000u;
static constexpr uint32_t DX = 0x5000u;
static constexpr uint32_t DY = 0x6000u;
static constexpr uint32_t DZ = 0x7000u;
static constexpr uint32_t K0 = 0x8000u;
static constexpr uint32_t K1 = 0x9000u;
static constexpr uint32_t K2 = 0xA000u;
static constexpr uint32_t D2 = 0xB000u;
static constexpr uint32_t NEGD = 0xC000u;
static constexpr uint32_t ID_S = 0xD000u;
static constexpr uint32_t T0 = 0xE000u;
static constexpr uint32_t SORT = 0xF000u;
static constexpr uint32_t SD = 0x11000u;
static constexpr uint32_t SI = 0x12000u;
static constexpr uint32_t OUT_IDX = 0x13000u;
static constexpr uint32_t OUT_DIST = 0x17000u;
static constexpr uint32_t OUT_NUM = 0x1B000u;
static_assert(OUT_NUM + 256u <= MAX_UB_BYTES, "Tiny UB overflow");
}  // namespace tiny_ub

__aicore__ __attribute__((always_inline)) inline void Split12F(float x, float& hi, float& lo)
{
    float c = 4097.0f * x;
    hi = c - (c - x);
    lo = x - hi;
}

static __aicore__ __attribute__((always_inline)) inline void TinyUnpackSortedToSdSi(
    int32_t R, uint8_t rReps, bool doSqrt)
{
    using namespace tiny_ub;
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(R * 2));
    vreducev2(UbU32(SD), UbU32(SORT), UbU32(M_EVEN), 1, 1, 0, 8, 0);
    vreducev2(UbU32(SI), UbU32(SORT), UbU32(M_ODD), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vabs(UbF32(SD), UbF32(SD), rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP1), UbF32(SD), 3.4e38f, rReps, 1, 1, 8, 8);
    if (doSqrt) vsqrt(UbF32(SD), UbF32(SD), rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void TinyCopySpecKVec(
    int32_t N, int32_t K, bool dupK64)
{
    using namespace tiny_ub;
    if (K == 64) {
        if (dupK64) {
            ResetMaskAll();
            vector_dup(UbI32(OUT_IDX), -1, static_cast<uint8_t>(N), 1, 1, 8, 8);
            vector_dup(UbF32(OUT_DIST), PosInfF(), static_cast<uint8_t>(N), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(UbI32(OUT_IDX), UbI32(SI), 0, static_cast<uint8_t>(N), 1, 1, 8, 4);
        vadds(UbF32(OUT_DIST), UbF32(SD), 0.0f, static_cast<uint8_t>(N), 1, 1, 8, 4);
        ResetMaskAll();
    } else if (K == 8) {
        set_vector_mask(0ULL, 0xFFULL);
        vadds(UbI32(OUT_IDX), UbI32(SI), 0, static_cast<uint8_t>(N), 1, 1, 1, 4);
        vadds(UbF32(OUT_DIST), UbF32(SD), 0.0f, static_cast<uint8_t>(N), 1, 1, 1, 4);
        ResetMaskAll();
    } else if (K == 16) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(UbI32(OUT_IDX), UbI32(SI), 0, static_cast<uint8_t>(N), 1, 1, 2, 4);
        vadds(UbF32(OUT_DIST), UbF32(SD), 0.0f, static_cast<uint8_t>(N), 1, 1, 2, 4);
        ResetMaskAll();
    }
}

__attribute__((noinline)) __aicore__ inline void TinyPackGeneralK(int32_t N, int32_t K)
{
    using namespace tiny_ub;
    const __ubuf__ int32_t* pSI = UbI32(SI);
    const __ubuf__ float* pSD = UbF32(SD);
    __ubuf__ int32_t* oI = UbI32(OUT_IDX);
    __ubuf__ float* oD = UbF32(OUT_DIST);
    int32_t copyK = K < 32 ? K : 32;
    float pinf = PosInfF();
    for (int32_t i = 0; i < N; ++i) {
        const __ubuf__ int32_t* sI = pSI + i * 32;
        const __ubuf__ float* sD = pSD + i * 32;
        __ubuf__ int32_t* dI = oI + i * K;
        __ubuf__ float* dD = oD + i * K;
        for (int32_t k = 0; k < copyK; ++k) { dI[k] = sI[k]; dD[k] = sD[k]; }
        for (int32_t k = copyK; k < K; ++k) { dI[k] = -1; dD[k] = pinf; }
    }
}

template <typename PtrF, typename PtrI>
static __aicore__ __attribute__((always_inline)) inline void TinyInsertSortPairs(
    PtrF rd, PtrI ri, int32_t cnt)
{
    for (int32_t a = 1; a < cnt; ++a) {
        float da = rd[a];
        int32_t ia = ri[a];
        int32_t p = a - 1;
        while (p >= 0 && (rd[p] > da || (rd[p] == da && ri[p] > ia))) {
            rd[p + 1] = rd[p];
            ri[p + 1] = ri[p];
            --p;
        }
        rd[p + 1] = da;
        ri[p + 1] = ia;
    }
}

static __aicore__ __attribute__((always_inline)) inline void TinyGuardFixRowPairs(
    FastBox& fb, const float px[32], const float py[32], const float pz[32], int32_t N)
{
    using namespace tiny_ub;
    const __ubuf__ uint32_t* pG = UbU32(CMP_GUARD);
    __ubuf__ uint32_t* pKeep = UbU32(CMP_KEEP);
    __ubuf__ float* pDist = UbF32(T0);
    for (int32_t i = 0; i < N; ++i) {
        uint32_t gm = pG[i];
        if (gm == 0u) continue;
        uint32_t km = pKeep[i];
        while (gm != 0u) {
            int32_t j = __builtin_ctz(gm);
            gm &= (gm - 1u);
            float exD = 0.0f;
            int32_t slot = i * 32 + j;
            if (ExactPairFastRaw(fb, px[i], py[i], pz[i], px[j], py[j], pz[j], pDist[slot], exD)) {
                pDist[slot] = exD;
                km |= (1u << j);
            } else {
                km &= ~(1u << j);
            }
        }
        pKeep[i] = km;
    }
}

static __aicore__ __attribute__((always_inline)) inline void TinyGuardSmallN8Row(
    FastBox& fb, const float px[32], const float py[32], const float pz[32],
    int32_t i, int32_t K, float epsTie)
{
    using namespace tiny_ub;
    const __ubuf__ float* pDist = UbF32(T0);
    float pinf = PosInfF();
    uint32_t km = UbU32(CMP_KEEP)[i] & UbU32(BASE_MASK)[i];
    float rd[8];
    int32_t ri[8];
    int32_t cnt = 0;
    while (km != 0u) {
        int32_t j = FastCtz32(km);
        km &= (km - 1u);
        rd[cnt] = pDist[i * 32 + j];
        ri[cnt] = j;
        ++cnt;
    }
    TinyInsertSortPairs(rd, ri, cnt);
    uint32_t refBits = 0u;
    for (int32_t a = 0; a + 1 < cnt; ++a) {
        if (rd[a + 1] - rd[a] < epsTie) refBits |= (3u << a);
    }
    if (refBits != 0u) {
        while (refBits != 0u) {
            int32_t k = FastCtz32(refBits);
            refBits &= (refBits - 1u);
            if (k >= cnt) break;
            int32_t j = ri[k];
            float exD = 0.0f;
            if (ExactPairFastRaw(fb, px[i], py[i], pz[i], px[j], py[j], pz[j], rd[k], exD)) {
                rd[k] = exD;
            } else {
                rd[k] = pinf;
                ri[k] = -1;
            }
        }
        TinyInsertSortPairs(rd, ri, cnt);
        while (cnt > 0 && ri[cnt - 1] < 0) --cnt;
    }
    int32_t tk = cnt < K ? cnt : K;
    __ubuf__ int32_t* dI = UbI32(OUT_IDX) + i * K;
    __ubuf__ float* dD = UbF32(OUT_DIST) + i * K;
    for (int32_t k = 0; k < tk; ++k) { dI[k] = ri[k]; dD[k] = rd[k]; }
    for (int32_t k = tk; k < K; ++k) { dI[k] = -1; dD[k] = pinf; }
    UbI32(OUT_NUM)[i] = tk;
}

static __aicore__ __attribute__((always_inline)) inline void TinyGuardReSortVec(
    int32_t N, int32_t R, uint8_t rReps, float epsTie)
{
    using namespace tiny_ub;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    ResetMaskAll();
    vmuls(UbF32(NEGD), UbF32(T0), -1.0f, rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32(NEGD), UbF32(NEGD), UbF32(NEGINF), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(ID_S), UbF32(J_ALL), UbF32(NEG1), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT), UbF32(NEGD), UbU32(ID_S), N);
    TinyUnpackSortedToSdSi(R, rReps, false);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(R));
    vreducev2(UbU32(T0), UbU32(SD), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP_ALL), UbF32(T0), 3.4e38f, rReps, 1, 1, 8, 8);
    vsub(UbF32(T0), UbF32(T0), UbF32(SD), rReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(T0), epsTie, rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP_ALL), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void TinySlowFixTieRow(
    FastBox& fb, const float px[32], const float py[32], const float pz[32],
    int32_t i, int32_t K, bool needExactTie, bool specPacked)
{
    using namespace tiny_ub;
    uint32_t tm = UbU32(CMP0)[i];
    int32_t vCnt = __builtin_popcount(UbU32(CMP1)[i]);
    if (tm == 0u || vCnt <= 1) {
        UbI32(OUT_NUM)[i] = vCnt < K ? vCnt : K;
        return;
    }
    __ubuf__ float* sd = UbF32(SD) + i * 32;
    __ubuf__ int32_t* si = UbI32(SI) + i * 32;
    float pinf = PosInfF();
    if (needExactTie) {
        uint32_t refBits = tm | (tm << 1);
        while (refBits != 0u) {
            int32_t k = __builtin_ctz(refBits);
            refBits &= (refBits - 1u);
            if (k >= vCnt) break;
            int32_t j = si[k];
            float exD = 0.0f;
            if (ExactPairFastRaw(fb, px[i], py[i], pz[i], px[j], py[j], pz[j], sd[k], exD)) {
                sd[k] = exD;
            } else {
                sd[k] = pinf;
                si[k] = -1;
            }
        }
    }
    TinyInsertSortPairs(sd, si, vCnt);
    int32_t origVCnt = vCnt;
    if (needExactTie) {
        while (vCnt > 0 && si[vCnt - 1] < 0) --vCnt;
    }
    if (specPacked) {
        __ubuf__ int32_t* dI = UbI32(OUT_IDX) + i * K;
        __ubuf__ float* dD = UbF32(OUT_DIST) + i * K;
        int32_t tk = vCnt < K ? vCnt : K;
        int32_t lim = origVCnt < K ? origVCnt : K;
        for (int32_t k = 0; k < tk; ++k) { dI[k] = si[k]; dD[k] = sd[k]; }
        for (int32_t k = tk; k < lim; ++k) { dI[k] = -1; dD[k] = pinf; }
    }
    UbI32(OUT_NUM)[i] = vCnt < K ? vCnt : K;
}

static __aicore__ __attribute__((always_inline)) inline bool TinySlowGuardPhase(
    FastBox& fb, const float px[32], const float py[32], const float pz[32],
    int32_t N, int32_t K, uint8_t rReps, float epsTie)
{
    using namespace tiny_ub;
    set_mask_norm();
    ResetMaskAll();
    vsqrt(UbF32(T0), UbF32(D2), rReps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    TinyGuardFixRowPairs(fb, px, py, pz, N);
    if (N <= 8 && K <= 16) {
        for (int32_t i = 0; i < N; ++i) TinyGuardSmallN8Row(fb, px, py, pz, i, K, epsTie);
        set_mask_norm();
        ResetMaskAll();
        return true;
    }
    TinyGuardReSortVec(N, N * 32, rReps, epsTie);
    return false;
}

static __aicore__ __attribute__((always_inline)) inline void TinySlowFinishPack(
    int32_t N, int32_t K, bool specPacked)
{
    if (specPacked) return;
    if (K == 8 || K == 16 || K == 64) {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        set_mask_norm();
        TinyCopySpecKVec(N, K, true);
    } else if (K != 32) {
        TinyPackGeneralK(N, K);
    }
}

__attribute__((noinline)) __aicore__ inline void TinySlowFixup(
    float rc, int32_t N, int32_t K, uint8_t rReps, float epsTie, bool forceAllGuard)
{
    using namespace tiny_ub;
    FastBox fb;
    InitFastBox(fb, UbF32(BOX), rc);
    const __ubuf__ float* raw = UbF32(RAW_POS);
    float px[32], py[32], pz[32];
    for (int32_t i = 0; i < N; ++i) {
        px[i] = raw[i * 3 + 0]; py[i] = raw[i * 3 + 1]; pz[i] = raw[i * 3 + 2];
    }
    __ubuf__ uint32_t* pG = UbU32(CMP_GUARD);
    const __ubuf__ uint32_t* pBase = UbU32(BASE_MASK);
    bool anyGuard = forceAllGuard;
    for (int32_t i = 0; i < N; ++i) {
        if (forceAllGuard) pG[i] = pBase[i];
        if (pG[i] != 0u) anyGuard = true;
    }
    if (anyGuard && TinySlowGuardPhase(fb, px, py, pz, N, K, rReps, epsTie)) return;
    bool needExactTie = (!fb.isOrtho || fb.maxL > 100.0f || anyGuard);
    bool specPacked = (!anyGuard) && (K == 8 || K == 16 || K == 64);
    for (int32_t i = 0; i < N; ++i) TinySlowFixTieRow(fb, px, py, pz, i, K, needExactTie, specPacked);
    TinySlowFinishPack(N, K, specPacked);
    set_mask_norm();
    ResetMaskAll();
}

__aicore__ __attribute__((always_inline)) inline void TinyOrthoTieSort(int32_t N, int32_t K)
{
    using namespace tiny_ub;
    const __ubuf__ uint32_t* pTieM = UbU32(CMP0);
    const __ubuf__ uint32_t* pValM = UbU32(CMP1);
    const __ubuf__ int32_t* pNum = UbI32(OUT_NUM);
    __ubuf__ float* pSD = UbF32(SD);
    __ubuf__ int32_t* pSI = UbI32(SI);
    bool specPacked = (K == 8 || K == 16 || K == 64);
    for (int32_t i = 0; i < N; ++i) {
        if (pTieM[i] == 0u) continue;
        int32_t vCnt = FastPop32(pValM[i]);
        if (vCnt <= 1) continue;
        __ubuf__ float* sd = pSD + i * 32;
        __ubuf__ int32_t* si = pSI + i * 32;
        TinyInsertSortPairs(sd, si, vCnt);
        if (specPacked) {
            __ubuf__ int32_t* dI = UbI32(OUT_IDX) + i * K;
            __ubuf__ float* dD = UbF32(OUT_DIST) + i * K;
            int32_t tk = pNum[i];
            for (int32_t k = 0; k < tk; ++k) { dI[k] = si[k]; dD[k] = sd[k]; }
        }
    }
}

}  // namespace neighbor_v5
