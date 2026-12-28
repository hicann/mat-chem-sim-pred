/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_C1_ROWS512_H
#define QIJI_RN_C1_ROWS512_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((cold, noinline)) static void RnC1RowNanFixFromGm(
    GM_ADDR xGm, GM_ADDR yGm, uint32_t globalRow, uint32_t localRow,
    float epsVal, float gVal, float bVal, uint32_t aff)
{
    __ubuf__ RnC1Rows512Ub* const ub = reinterpret_cast<__ubuf__ RnC1Rows512Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm) + static_cast<uint64_t>(globalRow) * 512u;
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm) + static_cast<uint64_t>(globalRow) * 512u;
    copy_gm_to_ubuf(&ub->sqBuf[0], gx, 0, 1, 64, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    float g = (aff != 0u) ? gVal : 1.0f;
    float bt = (aff != 0u) ? bVal : 0.0f;
    RnScalarNormalizeSeries(
        &ub->sqBuf[0], &ub->sqBuf[512u], 512u, 1u, epsVal, g, bt,
        &ub->meanOut[localRow], &ub->stdOut[localRow]);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(gy, &ub->sqBuf[512u], 0, 1, 64, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
}

__aicore__ static inline void RnC1Rows512ChunkStats(
    __ubuf__ RnC1Rows512Ub* ub, __ubuf__ float* curX, __ubuf__ float* curM,
    __ubuf__ float* curS, __ubuf__ float* curV, float epsVal, float gVal, uint32_t aff)
{
    float inv512 = 1.0f / 512.0f;
    vmul(&ub->sqBuf[0], curX, curX, 128, 1, 1, 1, 8, 8, 8);
    vcgadd(&ub->t1X[0], curX, 128, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(&ub->t1Q[0], &ub->sqBuf[0], 128, 1, 1, 8);
    vcgadd(&ub->t2X[0], &ub->t1X[0], 16, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(&ub->sums[0], &ub->t2X[0], 2, 1, 1, 8);
    vcgadd(&ub->t2Q[0], &ub->t1Q[0], 16, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(&ub->vars[0], &ub->t2Q[0], 2, 1, 1, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vmuls(curM, &ub->sums[0], inv512, 1, 1, 1, 8, 8);
    vmuls(&ub->vars[0], &ub->vars[0], inv512, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->tmpVec[0], curM, curM, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(&ub->vars[0], &ub->vars[0], &ub->tmpVec[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(curV, &ub->vars[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(curS, curV, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(&ub->tmpVec[0], curS, epsVal, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(&ub->invs[0], &ub->cOne[0], &ub->tmpVec[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (aff != 0u) {
        vmuls(&ub->invs[0], &ub->invs[0], gVal, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastM[0]),
          reinterpret_cast<__ubuf__ uint32_t*>(curM), 1, 8, 2);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastInv[0]),
          reinterpret_cast<__ubuf__ uint32_t*>(&ub->invs[0]), 1, 8, 2);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnC1Rows512ProcessLoop(
    __ubuf__ RnC1Rows512Ub* ub, __gm__ float* gx, __gm__ float* gy,
    uint32_t bStart, uint32_t cCnt, float epsVal, float gVal, float bVal, uint32_t aff)
{
    #pragma nounroll
    for (uint32_t ci = 0u; ci < cCnt; ++ci) {
        uint32_t sl = ci & 1u;
        __ubuf__ float* curX = &ub->xBuf[sl][0];
        __ubuf__ float* curY = &ub->yBuf[sl][0];
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(sl));
        RnC1Rows512ChunkStats(
            ub, curX, &ub->meanOut[ci * 16u], &ub->stdOut[ci * 16u], &ub->varOut[ci * 16u],
            epsVal, gVal, aff);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(sl));
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            vsub(curY + r * 512u, curX + r * 512u, &ub->bcastM[r * 8u], 8, 1, 1, 0, 8, 8, 0);
        }
        if (ci + 2u < cCnt) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(sl));
        }
        pipe_barrier(PIPE_V);
        if (ci + 2u < cCnt) {
            wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(sl));
            uint64_t nextOff = static_cast<uint64_t>(bStart + (ci + 2u) * 16u) * 512u;
            copy_gm_to_ubuf(curX, gx + nextOff, 0, 1, 1024, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(sl));
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            vmul(curY + r * 512u, curY + r * 512u, &ub->bcastInv[r * 8u], 8, 1, 1, 0, 8, 8, 0);
        }
        if (aff != 0u) {
            pipe_barrier(PIPE_V);
            vadds(curY, curY, bVal, 128, 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(sl));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(sl));
        copy_ubuf_to_gm(gy + static_cast<uint64_t>(bStart + ci * 16u) * 512u, curY, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(sl));
    }
}

__aicore__ static inline void RnC1Rows512Finalize(
    __ubuf__ RnC1Rows512Ub* ub, GM_ADDR xGm, GM_ADDR yGm, __gm__ float* gm, __gm__ float* gs,
    uint32_t bStart, uint32_t bCnt, float epsVal, float gVal, float bVal, uint32_t aff)
{
    uint8_t mRep = static_cast<uint8_t>((bCnt + 63u) >> 6);
    float scale1024 = 1024.0f;
    vcmpv_eq(&ub->mFinite[0], &ub->meanOut[0], &ub->meanOut[0], mRep, 1, 1, 1, 8, 8, 8);
    vmuls(&ub->varOut[0], &ub->varOut[0], scale1024, mRep, 1, 1, 8, 8);
    vmul(&ub->mSqOut[0], &ub->meanOut[0], &ub->meanOut[0], mRep, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    pipe_barrier(PIPE_V);
    vcmpv_ge(&ub->mStable[0], &ub->varOut[0], &ub->mSqOut[0], mRep, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(gm + bStart, &ub->meanOut[0], 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);
    copy_ubuf_to_gm(gs + bStart, &ub->stdOut[0], 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    bool anyFix = false;
    __ubuf__ uint64_t* f64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->mFinite[0]);
    __ubuf__ uint64_t* s64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->mStable[0]);
    for (uint32_t i = 0u; i < mRep; ++i) {
        uint32_t rem = bCnt - i * 64u;
        uint64_t need = (rem >= 64u) ? ~0ULL : ((1ULL << rem) - 1ULL);
        if (((f64[i] & s64[i]) & need) != need) {
            anyFix = true;
            break;
        }
    }
    if (__builtin_expect(anyFix, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        for (uint32_t r = 0u; r < bCnt; ++r) {
            uint32_t ok = ((ub->mFinite[r >> 3] & ub->mStable[r >> 3]) >> (r & 7u)) & 1u;
            if (ok == 0u) {
                RnC1RowNanFixFromGm(xGm, yGm, bStart + r, r, epsVal, gVal, bVal, aff);
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        copy_ubuf_to_gm(gm + bStart, &ub->meanOut[0], 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);
        copy_ubuf_to_gm(gs + bStart, &ub->stdOut[0], 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);
    }
}

__aicore__ static inline void RnC1Rows512Setup(
    __ubuf__ RnC1Rows512Ub* ub, __gm__ float* gx, GM_ADDR gammaGm, GM_ADDR betaGm,
    uint32_t bStart, uint32_t cCnt, uint32_t aff, float& gVal, float& bVal)
{
    gVal = 1.0f;
    bVal = 0.0f;
    if (aff != 0u) {
        copy_gm_to_ubuf(&ub->cOne[0], reinterpret_cast<__gm__ float*>(gammaGm), 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(&ub->tmpVec[0], reinterpret_cast<__gm__ float*>(betaGm), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        gVal = ub->cOne[0];
        bVal = ub->tmpVec[0];
    }
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);
    copy_gm_to_ubuf(&ub->xBuf[0][0], gx + static_cast<uint64_t>(bStart) * 512u, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    if (cCnt > 1u) {
        copy_gm_to_ubuf(&ub->xBuf[1][0], gx + static_cast<uint64_t>(bStart + 16u) * 512u, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

__aicore__ static inline void RnRunC1Rows512(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint64_t bWorkersAff, float epsVal)
{
    uint32_t batchVal = static_cast<uint32_t>(bWorkersAff & 0xFFFFFFFFULL);
    uint32_t nW = static_cast<uint32_t>((bWorkersAff >> 32) & 0xFFULL);
    uint32_t aff = static_cast<uint32_t>((bWorkersAff >> 40) & 1ULL);
    uint32_t wid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (nW == 0u || wid >= nW) {
        return;
    }
    uint32_t nChk = batchVal >> 4;
    uint32_t baseC = nChk / nW;
    uint32_t remC = nChk % nW;
    uint32_t cStart = wid * baseC + ((wid < remC) ? wid : remC);
    uint32_t cCnt = baseC + ((wid < remC) ? 1u : 0u);
    if (cCnt == 0u) {
        return;
    }
    uint32_t bStart = cStart << 4;
    uint32_t bCnt = cCnt << 4;
    __ubuf__ RnC1Rows512Ub* const ub = reinterpret_cast<__ubuf__ RnC1Rows512Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);

    float gVal = 1.0f;
    float bVal = 0.0f;
    RnC1Rows512Setup(ub, gx, gammaGm, betaGm, bStart, cCnt, aff, gVal, bVal);
    RnC1Rows512ProcessLoop(ub, gx, gy, bStart, cCnt, epsVal, gVal, bVal, aff);
    RnC1Rows512Finalize(ub, xGm, yGm, gm, gs, bStart, bCnt, epsVal, gVal, bVal, aff);
}

#endif

}

#endif
