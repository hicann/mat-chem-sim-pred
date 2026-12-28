/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_FALLBACK_H
#define QIJI_PE_FALLBACK_H

#include "kunit_pe_mask.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void PeFallbackCopyMode(
    __gm__ const uint32_t *xg, __gm__ uint32_t *zg,
    int64_t dimMain, int32_t wid, int32_t nw, uint64_t schedPair)
{
    int64_t bb = static_cast<int64_t>(schedPair & 0xFFFFFFFFULL);
    int64_t br = static_cast<int64_t>(schedPair >> 32);
    int64_t blo = static_cast<int64_t>(wid) * bb + ((wid < br) ? wid : br);
    int64_t bct = bb + ((wid < br) ? 1 : 0);
    int64_t wLo = blo << 3;
    int64_t wCt = (wid == nw - 1) ? (dimMain - wLo) : (bct << 3);
    for (int64_t pos = 0; pos < wCt; pos += 8192) {
        int32_t cnt = ((wCt - pos) > 8192) ? 8192 : static_cast<int32_t>(wCt - pos);
        PeLoadU32(PeUbPtr<uint32_t>(0u), xg + wLo + pos, cnt);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        PeStoreU32(zg + wLo + pos, PeUbPtr<uint32_t>(0u), cnt);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeFallbackPadMode(
    __gm__ const uint32_t *xg, __gm__ uint32_t *zg,
    int64_t rLo, int64_t rCt, int32_t seqL, int32_t patchD, int32_t useLast)
{
    __ubuf__ uint32_t *inUb = PeUbPtr<uint32_t>(0u);
    __ubuf__ uint32_t *outUb = PeUbPtr<uint32_t>(32896u);
    for (int64_t r = rLo; r < rLo + rCt; ++r) {
        uint32_t fv = 0u;
        for (int32_t pos = 0; pos < seqL; pos += 8192) {
            int32_t cnt = ((seqL - pos) > 8192) ? 8192 : (seqL - pos);
            PeLoadU32(inUb, xg + r * seqL + pos, cnt);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            if (useLast != 0 && pos + cnt == seqL) {
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                fv = inUb[cnt - 1];
            }
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            PeStoreU32(zg + r * patchD + pos, inUb, cnt);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        }
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(outUb, fv, 128, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (int32_t pos = seqL; pos < patchD; pos += 8192) {
            int32_t cnt = ((patchD - pos) > 8192) ? 8192 : (patchD - pos);
            PeStoreU32(zg + r * patchD + pos, outUb, cnt);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeFallbackOverlapMode(
    __gm__ const uint32_t *xg, __gm__ uint32_t *zg,
    int64_t rLo, int64_t rCt, int32_t seqL, int32_t patchD, int32_t numP, int32_t stepS)
{
    __ubuf__ uint32_t *inUb = PeUbPtr<uint32_t>(0u);
    for (int64_t r = rLo; r < rLo + rCt; ++r) {
        for (int32_t p = 0; p < numP; ++p) {
            int64_t xb = r * seqL + static_cast<int64_t>(p) * stepS;
            int64_t zb = (r * numP + p) * patchD;
            for (int32_t pos = 0; pos < patchD; pos += 8192) {
                int32_t cnt = ((patchD - pos) > 8192) ? 8192 : (patchD - pos);
                PeLoadU32(inUb, xg + xb + pos, cnt);
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                PeStoreU32(zg + zb + pos, inUb, cnt);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            }
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRunFallback(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask,
    int64_t dimMain, uint64_t packLd, uint64_t packCtrl, uint64_t schedPair)
{
    int32_t seqL = static_cast<int32_t>(packLd & 0xFFFFFFFFULL);
    int32_t patchD = static_cast<int32_t>(packLd >> 32);
    int32_t numP = static_cast<int32_t>(packCtrl & 0xFFFFFFULL);
    int32_t stepS = static_cast<int32_t>((packCtrl >> 24) & 0xFFFFFFULL);
    int32_t nw = static_cast<int32_t>((packCtrl >> 48) & 0xFFFULL);
    int32_t mode = static_cast<int32_t>((packCtrl >> 60) & 0x3ULL);
    int32_t useLast = static_cast<int32_t>((packCtrl >> 62) & 0x1ULL);
    int32_t wid = static_cast<int32_t>(get_block_idx());
    if (wid >= nw) {
        return;
    }
    __gm__ const uint32_t *xg = reinterpret_cast<__gm__ const uint32_t *>(x);
    __gm__ uint32_t *zg = reinterpret_cast<__gm__ uint32_t *>(z);
    int64_t totM = (mode == 2) ? static_cast<int64_t>(packLd)
                               : ((mode == 1) ? dimMain : (dimMain * numP));
    PeEmitMaskSlice(
        reinterpret_cast<__gm__ uint8_t *>(padMask), 164224u,
        totM, wid, 0, nw, (mode == 1) ? 0 : 1, 16384);
    if (mode == 2) {
        PeFallbackCopyMode(xg, zg, dimMain, wid, nw, schedPair);
        return;
    }
    int32_t rBase = static_cast<int32_t>(schedPair & 0xFFFFFFFFULL);
    int32_t rRem = static_cast<int32_t>(schedPair >> 32);
    int64_t rLo = static_cast<int64_t>(wid) * rBase + ((wid < rRem) ? wid : rRem);
    int64_t rCt = rBase + ((wid < rRem) ? 1 : 0);
    if (rCt <= 0) {
        return;
    }
    if (mode == 1) {
        PeFallbackPadMode(xg, zg, rLo, rCt, seqL, patchD, useLast);
        return;
    }
    PeFallbackOverlapMode(xg, zg, rLo, rCt, seqL, patchD, numP, stepS);
}

#endif

}

#endif
