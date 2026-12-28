/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_GENERAL_H
#define QIJI_RN_GENERAL_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((cold, noinline)) static void RnGeneralLoadTile(
    GM_ADDR xGm, uint64_t elemOff, uint32_t nr, uint32_t cLen, uint32_t chVal, uint32_t dstGapBlk)
{
    __ubuf__ RnGeneralUb* const ub = reinterpret_cast<__ubuf__ RnGeneralUb*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm) + elemOff;
    copy_gm_to_ubuf_align_b32(
        &ub->xBuf[0], gx, 0, static_cast<uint16_t>(nr), cLen * 4u,
        0, 0, (chVal - cLen) * 4u, dstGapBlk);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ static inline void RnGeneralFinishTileRead()
{
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
}

__aicore__ static inline void RnGeneralPassMean(
    __ubuf__ RnGeneralUb* ub, GM_ADDR xGm, uint64_t bOff,
    uint32_t seqLen, uint32_t chVal, uint32_t cLen, uint32_t gapBlk)
{
    #pragma nounroll
    for (uint32_t c = 0u; c < cLen; ++c) {
        ub->sumBuf[c] = 0.0f;
        ub->sqBuf[c] = 0.0f;
        ub->cntBuf[c] = 0u;
    }
    uint32_t rowIdx = 0u;
    #pragma nounroll
    while (rowIdx < seqLen) {
        uint32_t nr = ((seqLen - rowIdx) < 128u) ? (seqLen - rowIdx) : 128u;
        RnGeneralLoadTile(xGm, bOff + static_cast<uint64_t>(rowIdx) * chVal, nr, cLen, chVal, gapBlk);
        #pragma nounroll
        for (uint32_t i = 0u; i < nr; ++i) {
            const __ubuf__ float* xRow = &ub->xBuf[i * 64u];
            #pragma nounroll
            for (uint32_t c = 0u; c < cLen; ++c) {
                float val = xRow[c];
                if (val == val) {
                    ub->sumBuf[c] += val;
                    ub->cntBuf[c] += 1u;
                }
            }
        }
        RnGeneralFinishTileRead();
        rowIdx += 128u;
    }
    float qnan = RnQuietNanF32();
    #pragma nounroll
    for (uint32_t c = 0u; c < cLen; ++c) {
        uint32_t cnt = ub->cntBuf[c];
        ub->meanBuf[c] = (cnt > 0u) ? (ub->sumBuf[c] / static_cast<float>(static_cast<int32_t>(cnt))) : qnan;
    }
}

__aicore__ static inline void RnGeneralPassVar(
    __ubuf__ RnGeneralUb* ub, GM_ADDR xGm, uint64_t bOff,
    uint32_t seqLen, uint32_t chVal, uint32_t cLen, uint32_t gapBlk,
    bool aff, float epsVal)
{
    #pragma nounroll
    for (uint32_t r = 0u; r < seqLen; r += 128u) {
        uint32_t chunk = ((seqLen - r) < 128u) ? (seqLen - r) : 128u;
        RnGeneralLoadTile(xGm, bOff + static_cast<uint64_t>(r) * chVal, chunk, cLen, chVal, gapBlk);
        #pragma nounroll
        for (uint32_t j = 0u; j < chunk; ++j) {
            uint32_t base = j * 64u;
            #pragma nounroll
            for (uint32_t k = 0u; k < cLen; ++k) {
                float xv = ub->xBuf[base + k];
                if (xv == xv) {
                    float diff = xv - ub->meanBuf[k];
                    ub->sqBuf[k] += diff * diff;
                }
            }
        }
        RnGeneralFinishTileRead();
    }
    float qnan = RnQuietNanF32();
    #pragma nounroll
    for (uint32_t c = 0u; c < cLen; ++c) {
        uint32_t cnt = ub->cntBuf[c];
        if (cnt > 0u) {
            float sd = RnSqrtScalar(ub->sqBuf[c] / static_cast<float>(static_cast<int32_t>(cnt)));
            ub->stdBuf[c] = sd;
            float denom = sd + epsVal;
            float sc = (sd == 0.0f || denom == 0.0f) ? 0.0f : (1.0f / denom);
            ub->scaleBuf[c] = aff ? (sc * ub->gammaBuf[c]) : sc;
        } else {
            ub->stdBuf[c] = qnan;
            ub->scaleBuf[c] = qnan;
        }
    }
}

__aicore__ static inline void RnGeneralWriteBlock(
    __ubuf__ RnGeneralUb* ub, __gm__ float* gy, uint64_t off,
    uint32_t nr, uint32_t cLen, uint32_t chVal, uint32_t gapBlk)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        gy + off, &ub->yBuf[0],
        0, static_cast<uint16_t>(nr), cLen * 4u, 0, 0, gapBlk, (chVal - cLen) * 4u);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    RnGeneralFinishTileRead();
}

__aicore__ static inline void RnGeneralPassWrite(
    __ubuf__ RnGeneralUb* ub, GM_ADDR xGm, __gm__ float* gy, uint64_t bOff,
    uint32_t seqLen, uint32_t chVal, uint32_t cLen, uint32_t gapBlk, bool aff)
{
    float qnan = RnQuietNanF32();
    uint32_t tiles = (seqLen + 127u) / 128u;
    #pragma nounroll
    for (uint32_t t = 0u; t < tiles; ++t) {
        uint32_t rStart = t * 128u;
        uint32_t nr = ((seqLen - rStart) < 128u) ? (seqLen - rStart) : 128u;
        uint64_t gmOff = bOff + static_cast<uint64_t>(rStart) * chVal;
        RnGeneralLoadTile(xGm, gmOff, nr, cLen, chVal, gapBlk);
        #pragma nounroll
        for (uint32_t m = 0u; m < nr; ++m) {
            __ubuf__ float* yDst = &ub->yBuf[m * 64u];
            const __ubuf__ float* xSrc = &ub->xBuf[m * 64u];
            #pragma nounroll
            for (uint32_t ch = 0u; ch < cLen; ++ch) {
                float xVal = xSrc[ch];
                bool valid = (xVal == xVal) && (ub->cntBuf[ch] > 0u);
                float yn = (xVal - ub->meanBuf[ch]) * ub->scaleBuf[ch];
                yDst[ch] = valid ? (aff ? (yn + ub->betaBuf[ch]) : yn) : qnan;
            }
        }
        RnGeneralWriteBlock(ub, gy, gmOff, nr, cLen, chVal, gapBlk);
    }
}

__aicore__ static inline void RnGeneralRunTask(
    __ubuf__ RnGeneralUb* ub, GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm,
    __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t b, uint32_t c0, uint32_t seqLen, uint32_t chVal, bool aff, float epsVal)
{
    uint32_t cLen = ((chVal - c0) >= 64u) ? 64u : (chVal - c0);
    uint32_t gapBlk = 8u - ((cLen * 4u + 31u) >> 5);
    uint64_t bOff = static_cast<uint64_t>(b) * seqLen * chVal + c0;
    if (aff) {
        copy_gm_to_ubuf_align_b32(
            &ub->gammaBuf[0], reinterpret_cast<__gm__ float*>(gammaGm) + c0,
            0, 1, cLen * 4u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(
            &ub->betaBuf[0], reinterpret_cast<__gm__ float*>(betaGm) + c0,
            0, 1, cLen * 4u, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    }
    RnGeneralPassMean(ub, xGm, bOff, seqLen, chVal, cLen, gapBlk);
    RnGeneralPassVar(ub, xGm, bOff, seqLen, chVal, cLen, gapBlk, aff, epsVal);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        gm + static_cast<uint64_t>(b) * chVal + c0, &ub->meanBuf[0], 0, 1, cLen * 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(
        gs + static_cast<uint64_t>(b) * chVal + c0, &ub->stdBuf[0], 0, 1, cLen * 4u, 0, 0, 0, 0);
    RnGeneralPassWrite(ub, xGm, gy, bOff, seqLen, chVal, cLen, gapBlk, aff);
}

__aicore__ static inline void RnRunGeneral(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint32_t batchVal, uint32_t seqLen, uint32_t chVal, uint32_t affFlag, float epsVal)
{
    uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t blkNum = static_cast<uint32_t>(AscendC::GetBlockNum());
    uint32_t cChunks = (chVal + 63u) >> 6;
    if (blkNum == 0u || cChunks == 0u) {
        return;
    }
    uint32_t totalTasks = batchVal * cChunks;
    uint32_t baseT = totalTasks / blkNum;
    uint32_t remT = totalTasks % blkNum;
    uint32_t t0 = blkIdx * baseT + ((blkIdx < remT) ? blkIdx : remT);
    uint32_t tCnt = baseT + ((blkIdx < remT) ? 1u : 0u);
    if (tCnt == 0u) {
        return;
    }
    bool aff = (affFlag != 0u);
    __ubuf__ RnGeneralUb* const ub = reinterpret_cast<__ubuf__ RnGeneralUb*>(0u);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);

    #pragma nounroll
    for (uint32_t tk = t0; tk < t0 + tCnt; ++tk) {
        uint32_t b = tk / cChunks;
        uint32_t c0 = (tk % cChunks) << 6;
        RnGeneralRunTask(ub, xGm, gammaGm, betaGm, gy, gm, gs, b, c0, seqLen, chVal, aff, epsVal);
    }
}

#endif

}

#endif
