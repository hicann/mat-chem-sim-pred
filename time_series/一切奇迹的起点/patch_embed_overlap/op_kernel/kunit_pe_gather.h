/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_GATHER_H
#define QIJI_PE_GATHER_H

#include "kunit_pe_mask.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void PeBuildMicroIdx(
    __ubuf__ int32_t *idxUb, int32_t nRows, int32_t numP, int32_t patchD, int32_t seqL, int32_t stepS)
{
    int32_t rowB = seqL << 2;
    int32_t stepB = stepS << 2;
    __ubuf__ uint64_t *i64 = reinterpret_cast<__ubuf__ uint64_t *>(idxUb);
    int32_t q = 0;
    int32_t hd = patchD >> 1;
    uint64_t ro = 0ULL;
    for (int32_t r = 0; r < nRows; ++r) {
        uint64_t po = ro;
        for (int32_t p = 0; p < numP; ++p) {
            uint64_t c = po;
            for (int32_t h = 0; h < hd; ++h) {
                i64[q++] = c | ((c + 4ULL) << 32);
                c += 8ULL;
            }
            po += static_cast<uint64_t>(stepB);
        }
        ro += static_cast<uint64_t>(rowB);
    }
    while (q < 32) {
        i64[q++] = 0ULL;
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRunGatherMicro(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, uint64_t desc)
{
    if (get_block_idx() != 0) {
        return;
    }
    int32_t stepS = static_cast<int32_t>(desc & 0x3FFULL);
    int32_t patchD = static_cast<int32_t>((desc >> 10) & 0x3FFULL);
    int32_t numP = static_cast<int32_t>((desc >> 20) & 0x1FFFULL);
    int32_t seqL = static_cast<int32_t>((desc >> 33) & 0x1FFFULL);
    int32_t nRows = static_cast<int32_t>((desc >> 46) & 0xFFFULL);
    __ubuf__ uint32_t *inUb = PeUbPtr<uint32_t>(0u);
    __ubuf__ uint32_t *outUb = PeUbPtr<uint32_t>(4224u);
    __ubuf__ int32_t *idxUb = PeUbPtr<int32_t>(8448u);
    int32_t outN = nRows * numP * patchD;
    PeLoadU32(inUb, reinterpret_cast<__gm__ const uint32_t *>(x), nRows * seqL);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PeEmitMaskScalarB8(
        reinterpret_cast<__gm__ uint8_t *>(padMask), 16384u, nRows * numP, 0x0101010101010101ULL);
    PeBuildMicroIdx(idxUb, nRows, numP, patchD, seqL, stepS);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, (outN == 64) ? ~0ULL : ((1ULL << outN) - 1ULL));
    vgather(outUb, reinterpret_cast<__ubuf__ uint32_t *>(idxUb), 0u, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    PeStoreU32(reinterpret_cast<__gm__ uint32_t *>(z), outUb, outN);
}

__aicore__ __attribute__((always_inline)) inline void PeSeedSmallIdx(
    __ubuf__ int32_t *idxUb, int32_t seedP, int32_t patchD, int32_t stepB, int32_t rowOut)
{
    __ubuf__ uint64_t *d64 = reinterpret_cast<__ubuf__ uint64_t *>(idxUb);
    int32_t q = 0;
    int32_t hd = patchD >> 1;
    uint64_t rb = 0ULL;
    for (int32_t p = 0; p < seedP; ++p) {
        uint64_t c = rb;
        for (int32_t h = 0; h < hd; ++h) {
            d64[q++] = c | ((c + 4ULL) << 32);
            c += 8ULL;
        }
        rb += static_cast<uint64_t>(stepB);
    }
    int32_t padEnd = (rowOut + 63) & ~63;
    for (int32_t k = rowOut; k < padEnd; ++k) {
        idxUb[k] = 0;
    }
}

__aicore__ __attribute__((always_inline)) inline void PeExpandSmallIdx(
    __ubuf__ int32_t *idxUb, int32_t seedP, int32_t numP, int32_t patchD, int32_t stepB)
{
    set_mask_norm();
    int32_t built = seedP;
    while (built < numP) {
        int32_t span = numP - built;
        if (span > built) {
            span = built;
        }
        PeVaddsVec(idxUb + built * patchD, idxUb, built * stepB, span * patchD);
        pipe_barrier(PIPE_V);
        built += span;
    }
}

__aicore__ __attribute__((always_inline)) inline void PeGatherSmallRows(
    __ubuf__ uint32_t *outUb, __ubuf__ uint32_t *idxU32, int32_t rLen, int32_t rowOut, int32_t rowB)
{
    set_mask_norm();
    int32_t full = rowOut >> 6;
    int32_t rem = rowOut & 63;
    if (full > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t r8 = static_cast<uint8_t>(full);
        for (int32_t r = 0; r < rLen; ++r) {
            vgather(outUb + r * rowOut, idxU32, static_cast<uint32_t>(r * rowB), 8, r8);
        }
    }
    if (rem > 0) {
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        int32_t po = full << 6;
        for (int32_t r = 0; r < rLen; ++r) {
            vgather(outUb + r * rowOut + po, idxU32 + po, static_cast<uint32_t>(r * rowB), 8, 1);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline int32_t PeChooseSeedP(int32_t numP, int32_t patchD, int32_t rowOut)
{
    if (rowOut <= 64 || numP <= 8) {
        return numP;
    }
    int32_t seedP = ((patchD & 3) == 0) ? 4 : 8;
    return (seedP > numP) ? numP : seedP;
}

__aicore__ __attribute__((always_inline)) inline void PePrepSmallMaskUb(int32_t mTot)
{
    __ubuf__ uint64_t *m64 = PeUbPtr<uint64_t>(66048u);
    int32_t mq = (mTot + 7) >> 3;
    for (int32_t k = 0; k < mq; ++k) {
        m64[k] = 0x0101010101010101ULL;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
}

__aicore__ __attribute__((always_inline)) inline void PeExecGatherSmallCore(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask,
    int32_t stepS, int32_t patchD, int32_t numP, int32_t seqL,
    int32_t r0, int32_t rLen, int32_t mTot, bool emitM)
{
    int32_t rowOut = numP * patchD;
    __ubuf__ uint32_t *inUb = PeUbPtr<uint32_t>(0u);
    __ubuf__ uint32_t *outUb = PeUbPtr<uint32_t>(16512u);
    __ubuf__ int32_t *idxUb = PeUbPtr<int32_t>(33024u);
    PeLoadU32(inUb, reinterpret_cast<__gm__ const uint32_t *>(x) + r0 * seqL, rLen * seqL);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    int32_t stepB = stepS << 2;
    int32_t seedP = PeChooseSeedP(numP, patchD, rowOut);
    PeSeedSmallIdx(idxUb, seedP, patchD, stepB, rowOut);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    if (emitM) {
        PePrepSmallMaskUb(mTot);
    }
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    PeExpandSmallIdx(idxUb, seedP, numP, patchD, stepB);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PeGatherSmallRows(outUb, reinterpret_cast<__ubuf__ uint32_t *>(idxUb), rLen, rowOut, seqL << 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ uint32_t *>(z) + r0 * rowOut, outUb,
        0, 1, static_cast<uint16_t>((rLen * rowOut) >> 3), 0, 0);
    if (emitM) {
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm_align_b8(
            reinterpret_cast<__gm__ uint8_t *>(padMask), PeUbPtr<uint8_t>(66048u),
            0, 1, static_cast<uint32_t>(mTot), 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRunGatherSmall(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, uint64_t desc)
{
    int32_t sb = static_cast<int32_t>(get_block_idx());
    if (sb >= 2) {
        return;
    }
    int32_t stepS = static_cast<int32_t>(desc & 0x3FFULL);
    int32_t patchD = static_cast<int32_t>((desc >> 10) & 0x3FFULL);
    int32_t numP = static_cast<int32_t>((desc >> 20) & 0x1FFFULL);
    int32_t seqL = static_cast<int32_t>((desc >> 33) & 0x1FFFULL);
    int32_t nRows = static_cast<int32_t>((desc >> 46) & 0xFFFULL);
    int32_t rowOut = numP * patchD;
    int32_t mTot = nRows * numP;
    bool soloR = (nRows <= 4 && nRows * seqL <= 4096 && nRows * rowOut <= 4096);
    if (soloR && sb != 0) {
        if (mTot > 0) {
            PeEmitMaskScalarB8(
                reinterpret_cast<__gm__ uint8_t *>(padMask), 32u, mTot, 0x0101010101010101ULL);
        }
        return;
    }
    int32_t splitR = (nRows + 1) >> 1;
    int32_t r0 = soloR ? 0 : ((sb == 0) ? 0 : splitR);
    int32_t rLen = soloR ? nRows : ((sb == 0) ? splitR : (nRows - splitR));
    if (rLen <= 0) {
        return;
    }
    bool emitM = (!soloR && sb == 1 && mTot > 0);
    PeExecGatherSmallCore(x, z, padMask, stepS, patchD, numP, seqL, r0, rLen, mTot, emitM);
}

#endif

}

#endif
