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

struct TinyBoxInfo {
    float L0, L4, L8;
    float i0, i4, i8;
    float maxL;
    float rcGuard2;
    bool isOrtho;
};

static __aicore__ __attribute__((always_inline)) inline void TinyInitStaticTables(
    int32_t N, int32_t K, uint8_t rReps)
{
    using namespace tiny_ub;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(M_EVEN), 0x55555555, 1, 1, 1, 8, 8);
    vector_dup(UbI32(M_ODD), static_cast<int32_t>(0xAAAAAAAAu), 1, 1, 1, 8, 8);
    vector_dup(UbU32(CMP_PTR), CMP_KEEP, 1, 1, 1, 8, 0);
    vector_dup(UbF32(NEGINF), NegInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbI32(NEG1), -1, 1, 1, 1, 8, 8);
    vector_dup(UbF32(PX32), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(UbF32(PY32), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(UbF32(PZ32), 0.0f, 1, 1, 1, 8, 8);
    if (K == 64) {
        vector_dup(UbI32(OUT_IDX), -1, static_cast<uint8_t>(N), 1, 1, 8, 8);
        vector_dup(UbF32(OUT_DIST), PosInfF(), static_cast<uint8_t>(N), 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(CMP_PTR));
    __ubuf__ uint64_t* pm0 = UbU64(M0);
    __ubuf__ uint64_t* pm1 = UbU64(M1);
    __ubuf__ uint64_t* pm2 = UbU64(M2);
    pm0[0] = 0x9249249249249249ULL; pm0[1] = 0x4924924924924924ULL;
    pm1[0] = 0x2492492492492492ULL; pm1[1] = 0x9249249249249249ULL;
    pm2[0] = 0x4924924924924924ULL; pm2[1] = 0x2492492492492492ULL;
    __ubuf__ uint64_t* pSh = UbU64(SHIFT1);
    pSh[0] = 0xFFFFFFFFFFFFFFFEULL;
    for (int32_t k = 1; k < static_cast<int32_t>(rReps); ++k) pSh[k] = 0xFFFFFFFFFFFFFFFFULL;
    __ubuf__ uint64_t* pj64 = UbU64(J_64);
    int32_t jPairs = (N + 1) >> 1;
    for (int32_t k = 0; k < jPairs; ++k) {
        uint64_t lo = static_cast<uint64_t>(k * 2);
        pj64[k] = lo | ((lo + 1ULL) << 32);
    }
    uint32_t validRowBits = (N == 32) ? 0xFFFFFFFFu : ((1u << N) - 1u);
    __ubuf__ uint32_t* pBaseM = UbU32(BASE_MASK);
    for (int32_t i = 0; i < N; ++i) pBaseM[i] = validRowBits & ~(1u << i);
    for (int32_t i = N; i < 32; ++i) pBaseM[i] = 0u;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline TinyBoxInfo TinyParseBoxInfo(float rc)
{
    using namespace tiny_ub;
    const __ubuf__ float* bx = UbF32(BOX);
    TinyBoxInfo bi;
    bi.L0 = bx[0]; bi.L4 = bx[4]; bi.L8 = bx[8];
    bi.isOrtho = (bx[1] == 0.0f && bx[2] == 0.0f && bx[3] == 0.0f && bx[5] == 0.0f &&
                  bx[6] == 0.0f && bx[7] == 0.0f && bi.L0 > 0.0f && bi.L4 > 0.0f && bi.L8 > 0.0f);
    float maxL = AbsF(bx[0]);
    for (int32_t t = 1; t < 9; ++t) {
        float av = AbsF(bx[t]);
        if (av > maxL) maxL = av;
    }
    bi.maxL = maxL;
    float rg = rc + (rc * 0.005f + maxL * 2e-4f + 0.01f);
    bi.rcGuard2 = rg * rg;
    bi.i0 = bi.isOrtho ? (1.0f / bi.L0) : 0.0f;
    bi.i4 = bi.isOrtho ? ((bi.L4 == bi.L0) ? bi.i0 : (1.0f / bi.L4)) : 0.0f;
    bi.i8 = bi.isOrtho ? ((bi.L8 == bi.L0) ? bi.i0 : ((bi.L8 == bi.L4) ? bi.i4 : (1.0f / bi.L8))) : 0.0f;
    return bi;
}

static __aicore__ __attribute__((always_inline)) inline void TinyOrthoWrapAndDiff(
    const TinyBoxInfo& bi, uint8_t nEven, uint8_t brcbReps)
{
    using namespace tiny_ub;
    float l0h, l0l, l4h, l4l, l8h, l8l;
    Split12F(-2.0f * bi.L0, l0h, l0l);
    Split12F(-2.0f * bi.L4, l4h, l4l);
    Split12F(-2.0f * bi.L8, l8h, l8l);
    vmuls(UbF32(U0), UbF32(PX32), bi.i0 * 0.5f, 1, 1, 1, 8, 8);
    vmuls(UbF32(U1), UbF32(PY32), bi.i4 * 0.5f, 1, 1, 1, 8, 8);
    vmuls(UbF32(U2), UbF32(PZ32), bi.i8 * 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(WM0), UbF32(U0), 1, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(WM1), UbF32(U1), 1, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(WM2), UbF32(U2), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(UbF32(PX32), UbF32(WM0), l0h, 1, 1, 1, 8, 8);
    vaxpy(UbF32(PY32), UbF32(WM1), l4h, 1, 1, 1, 8, 8);
    vaxpy(UbF32(PZ32), UbF32(WM2), l8h, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (l0l != 0.0f) vaxpy(UbF32(PX32), UbF32(WM0), l0l, 1, 1, 1, 8, 8);
    if (l4l != 0.0f) vaxpy(UbF32(PY32), UbF32(WM1), l4l, 1, 1, 1, 8, 8);
    if (l8l != 0.0f) vaxpy(UbF32(PZ32), UbF32(WM2), l8l, 1, 1, 1, 8, 8);
    if (l0l != 0.0f || l4l != 0.0f || l8l != 0.0f) pipe_barrier(PIPE_V);
    vbrcb(UbU32(XB), UbU32(PX32), 1, 8, brcbReps);
    vbrcb(UbU32(YB), UbU32(PY32), 1, 8, brcbReps);
    vbrcb(UbU32(ZB), UbU32(PZ32), 1, 8, brcbReps);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vsub(UbF32(DX), UbF32(XB), UbF32(PX32), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(DY), UbF32(YB), UbF32(PY32), nEven, 1, 0, 1, 4, 1, 0);
    vsub(UbF32(DZ), UbF32(ZB), UbF32(PZ32), nEven, 1, 0, 1, 4, 1, 0);
    ResetMaskAll();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void TinyOrthoComputeD2(
    const TinyBoxInfo& bi, uint8_t nEven, uint8_t brcbReps, uint8_t rReps)
{
    using namespace tiny_ub;
    TinyOrthoWrapAndDiff(bi, nEven, brcbReps);
    vmuls(UbF32(K0), UbF32(DX), static_cast<float>(bi.i0), rReps, 1, 1, 8, 8);
    vmuls(UbF32(K1), UbF32(DY), static_cast<float>(bi.i4), rReps, 1, 1, 8, 8);
    vmuls(UbF32(K2), UbF32(DZ), static_cast<float>(bi.i8), rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(K0), UbF32(K0), rReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(K1), UbF32(K1), rReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(K2), UbF32(K2), rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(UbF32(DX), UbF32(K0), -bi.L0, rReps, 1, 1, 8, 8);
    vaxpy(UbF32(DY), UbF32(K1), -bi.L4, rReps, 1, 1, 8, 8);
    vaxpy(UbF32(DZ), UbF32(K2), -bi.L8, rReps, 1, 1, 8, 8);
    if (bi.maxL > 128.0f) {
        vabs(UbF32(K0), UbF32(K0), rReps, 1, 1, 8, 8);
        vabs(UbF32(K1), UbF32(K1), rReps, 1, 1, 8, 8);
        vabs(UbF32(K2), UbF32(K2), rReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmul(UbF32(D2), UbF32(DX), UbF32(DX), rReps, 1, 1, 1, 8, 8, 8);
    if (bi.maxL > 128.0f) vmax(UbF32(K0), UbF32(K0), UbF32(K1), rReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(D2), UbF32(DY), UbF32(DY), rReps, 1, 1, 1, 8, 8, 8);
    if (bi.maxL > 128.0f) vmax(UbF32(K0), UbF32(K0), UbF32(K2), rReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(D2), UbF32(DZ), UbF32(DZ), rReps, 1, 1, 1, 8, 8, 8);
    if (bi.maxL > 128.0f) {
        vector_dup(UbU32(CMP_GUARD), 0u, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_gt(UbU8(CMP0), UbF32(K0), 0.5f, rReps, 1, 1, 8, 8);
        vcmpvs_lt(UbU8(CMP1), UbF32(D2), static_cast<float>(bi.rcGuard2), rReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16(CMP_GUARD), UbU16(CMP0), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void TinyScoreSortAndDetectTies(
    const TinyBoxInfo& bi, int32_t N, int32_t K, int32_t R, uint8_t rReps,
    float rc2, float epsCut2, float epsTie)
{
    using namespace tiny_ub;
    vcmpvs_lt(UbU8(CMP0), UbF32(D2), rc2, rReps, 1, 1, 8, 8);
    vadds(UbF32(T0), UbF32(D2), -rc2, rReps, 1, 1, 8, 8);
    vmuls(UbF32(NEGD), UbF32(D2), -1.0f, rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP_KEEP), UbU16(CMP0), UbU16(BASE_MASK), 1, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(T0), UbF32(T0), rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32(NEGD), UbF32(NEGD), UbF32(NEGINF), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(ID_S), UbF32(J_ALL), UbF32(NEG1), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vcmpvs_lt(UbU8(CMP0), UbF32(T0), epsCut2, rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT), UbF32(NEGD), UbU32(ID_S), N);
    if (bi.isOrtho && bi.maxL <= 128.0f) {
        vand(UbU16(CMP_GUARD), UbU16(CMP0), UbU16(BASE_MASK), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vor(UbU16(CMP_GUARD), UbU16(CMP_GUARD), UbU16(CMP0), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16(CMP_GUARD), UbU16(CMP_GUARD), UbU16(BASE_MASK), 1, 1, 1, 1, 8, 8, 8);
    }
    TinyUnpackSortedToSdSi(R, rReps, true);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(R));
    vreducev2(UbU32(T0), UbU32(SD), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vsub(UbF32(T0), UbF32(T0), UbF32(SD), rReps, 1, 1, 1, 8, 8, 8);
    TinyCopySpecKVec(N, K, false);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(T0), epsTie, rReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void TinyCollectFlagsAndCounts(
    int32_t N, int32_t K, uint64_t& gOr64, uint64_t& tOr64)
{
    using namespace tiny_ub;
    const __ubuf__ uint64_t* pG64 = UbU64(CMP_GUARD);
    const __ubuf__ uint64_t* pT64 = UbU64(CMP0);
    const __ubuf__ uint64_t* pV64 = UbU64(CMP1);
    __ubuf__ int32_t* pNum = UbI32(OUT_NUM);
    gOr64 = 0ULL;
    tOr64 = 0ULL;
    int32_t nPairs = N >> 1;
    for (int32_t p = 0; p < nPairs; ++p) {
        gOr64 |= pG64[p];
        tOr64 |= pT64[p];
        uint64_t vw = pV64[p];
        int32_t c0 = FastPop32(static_cast<uint32_t>(vw));
        int32_t c1 = FastPop32(static_cast<uint32_t>(vw >> 32));
        pNum[p * 2] = c0 < K ? c0 : K;
        pNum[p * 2 + 1] = c1 < K ? c1 : K;
    }
    if ((N & 1) != 0) {
        int32_t iLast = N - 1;
        gOr64 |= UbU32(CMP_GUARD)[iLast];
        tOr64 |= UbU32(CMP0)[iLast];
        int32_t vc = FastPop32(UbU32(CMP1)[iLast]);
        pNum[iLast] = vc < K ? vc : K;
    }
}

static __aicore__ __attribute__((always_inline)) inline void TinyCollectFlagsAndFinalize(
    const TinyBoxInfo& bi, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, uint8_t rReps,
    float rc, float epsTie, bool extremeCond)
{
    using namespace tiny_ub;
    uint64_t gOr64 = 0ULL, tOr64 = 0ULL;
    TinyCollectFlagsAndCounts(N, K, gOr64, tOr64);
    if (extremeCond || gOr64 != 0ULL || (tOr64 != 0ULL && (!bi.isOrtho || bi.maxL > 100.0f))) {
        TinySlowFixup(rc, N, K, rReps, epsTie, extremeCond);
    } else {
        if (tOr64 != 0ULL) TinyOrthoTieSort(N, K);
        if (K == 1) {
            for (int32_t i = 0; i < N; ++i) {
                UbI32(OUT_IDX)[i] = UbI32(SI)[i * 32];
                UbF32(OUT_DIST)[i] = UbF32(SD)[i * 32];
            }
        } else if (K != 8 && K != 16 && K != 32 && K != 64) {
            TinyPackGeneralK(N, K);
        }
    }
    int64_t outSlotOff = static_cast<int64_t>(b) * N * K * 4LL;
    uint32_t outSlotBytes = static_cast<uint32_t>(N * K) * 4u;
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    CopyUbToGmBytes(idxGm, outSlotOff, (K == 32) ? SI : OUT_IDX, outSlotBytes);
    CopyUbToGmBytes(distGm, outSlotOff, (K == 32) ? SD : OUT_DIST, outSlotBytes);
    CopyUbToGmBytes(numGm, static_cast<int64_t>(b) * N * 4LL, OUT_NUM, static_cast<uint32_t>(N) * 4u);
}

static __aicore__ __attribute__((always_inline)) inline void TinyProcessOneBatch(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t b0, int32_t N, int32_t K, int32_t R,
    uint8_t nEven, uint8_t brcbReps, uint8_t rReps, float rc, float rc2)
{
    using namespace tiny_ub;
    if (b > b0) {
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        CopyGmToUbBytes(boxGm, static_cast<int64_t>(b) * 36LL, BOX, 36u);
        CopyGmToUbBytes(posGm, static_cast<int64_t>(b) * N * 12LL, RAW_POS, static_cast<uint32_t>(N) * 12u);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    TinyBoxInfo bi = TinyParseBoxInfo(rc);
    float condFast = 1.0f;
    bool extremeCond = false;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (b == b0) {
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(UbI32(J_ALL), UbI32(J_64), 0, static_cast<uint8_t>(N), 1, 1, 4, 0);
    }
    Deinterleave3F32(RAW_POS, PX32, PY32, PZ32, M0, M1, M2, N);
    if (bi.isOrtho) TinyOrthoComputeD2(bi, nEven, brcbReps, rReps);
    else TinyTricComputeD2(nEven, brcbReps, rReps, bi.maxL, bi.rcGuard2, condFast, extremeCond);
    float condCap = condFast < 16.0f ? condFast : 16.0f;
    float errD = rc * 5e-5f + bi.maxL * (bi.isOrtho ? 2e-6f : (5e-6f * condCap)) + 1e-5f;
    float epsCut2 = 2.0f * rc * errD + errD * errD;
    float epsTie = bi.isOrtho ? (rc * 2e-6f + bi.maxL * 5e-7f + 2e-6f)
                              : (rc * 1e-5f + bi.maxL * (2e-6f * (condFast < 8.0f ? condFast : 8.0f)) + 5e-6f);
    TinyScoreSortAndDetectTies(bi, N, K, R, rReps, rc2, epsCut2, epsTie);
    TinyCollectFlagsAndFinalize(bi, idxGm, distGm, numGm, b, N, K, rReps, rc, epsTie, extremeCond);
}

__aicore__ inline void neighbor_tiny_allpairs_kernel_impl(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t N, int32_t K, float rc)
{
    using namespace tiny_ub;
    set_atomic_none();
    int32_t cid = GetBlockIdx();
    int32_t cores = GetBlockNum();
    const int32_t safeCores = (cores > 0) ? cores : 1;
    int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(cid) * B) / safeCores);
    int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(cid + 1) * B) / safeCores);
    if (b0 >= b1) return;
    CopyGmToUbBytes(boxGm, static_cast<int64_t>(b0) * 36LL, BOX, 36u);
    CopyGmToUbBytes(posGm, static_cast<int64_t>(b0) * N * 12LL, RAW_POS, static_cast<uint32_t>(N) * 12u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    int32_t R = N * 32;
    uint8_t rReps = static_cast<uint8_t>(((R + 63) & ~63) >> 6);
    uint8_t nEven = static_cast<uint8_t>((N + 1) & ~1);
    uint8_t brcbReps = static_cast<uint8_t>((static_cast<int32_t>(nEven) + 7) >> 3);
    TinyInitStaticTables(N, K, rReps);
    for (int32_t b = b0; b < b1; ++b) {
        TinyProcessOneBatch(posGm, boxGm, idxGm, distGm, numGm,
                            b, b0, N, K, R, nEven, brcbReps, rReps, rc, rc * rc);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace neighbor_v5
