/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_MASK_H
#define QIJI_PE_MASK_H

#include "kunit_pe_common.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void PeEmitMaskScalar(
    __gm__ uint8_t *gmDst, uintptr_t ubOff, int32_t nBytes, uint64_t pat)
{
    __ubuf__ uint64_t *m64 = PeUbPtr<uint64_t>(ubOff);
    int32_t q = (nBytes + 7) >> 3;
    for (int32_t k = 0; k < q; ++k) {
        m64[k] = pat;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    PeStoreU8(gmDst, PeUbPtr<uint8_t>(ubOff), nBytes);
}

__aicore__ __attribute__((always_inline)) inline void PeEmitMaskScalarB8(
    __gm__ uint8_t *gmDst, uintptr_t ubOff, int32_t nBytes, uint64_t pat)
{
    __ubuf__ uint64_t *m64 = PeUbPtr<uint64_t>(ubOff);
    int32_t q = (nBytes + 7) >> 3;
    for (int32_t k = 0; k < q; ++k) {
        m64[k] = pat;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b8(
        gmDst, PeUbPtr<uint8_t>(ubOff), 0, 1, static_cast<uint32_t>(nBytes), 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void PeFillMaskUb(
    __ubuf__ int16_t *p16, int32_t n16, int16_t pv)
{
    set_mask_norm();
    int32_t full = n16 >> 7;
    int32_t pos = 0;
    int16_t dupVal = pv;
    if (full > 0) {
        set_vector_mask(~0ULL, ~0ULL);
        while (full > 0) {
            int32_t st = (full > 255) ? 255 : full;
            vector_dup(p16 + pos, dupVal, static_cast<uint8_t>(st), 1, 1, 8, 0);
            pos += (st << 7);
            full -= st;
        }
    }
    int32_t rem = n16 & 127;
    if (rem > 0) {
        uint64_t hiMask = (rem <= 64) ? 0ULL : ((1ULL << (rem - 64)) - 1ULL);
        uint64_t loMask = (rem >= 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        set_vector_mask(hiMask, loMask);
        vector_dup(p16 + pos, dupVal, 1, 1, 1, 8, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeEmitMaskVec(
    __gm__ uint8_t *gmDst, uintptr_t ubOff, int64_t beg, int64_t len, uint8_t val, int32_t cap)
{
    if (len <= 0) {
        return;
    }
    int32_t sp = (len > cap) ? cap : static_cast<int32_t>(len);
    int16_t pv = (val != 0) ? static_cast<int16_t>(0x0101) : static_cast<int16_t>(0);
    int32_t n16 = ((sp + 31) & ~31) >> 1;
    PeFillMaskUb(PeUbPtr<int16_t>(ubOff), n16, pv);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    int64_t done = 0;
    while (done < len) {
        int64_t left = len - done;
        int32_t ch = (left > cap) ? cap : static_cast<int32_t>(left);
        PeStoreU8(gmDst + beg + done, PeUbPtr<uint8_t>(ubOff), ch);
        done += ch;
    }
}

__aicore__ __attribute__((always_inline)) inline void PeCalcMaskBounds(
    int64_t totM, int32_t rel, int32_t act, int64_t &lo, int64_t &hi)
{
    if (act <= 0) {
        lo = 0;
        hi = 0;
        return;
    }
    if (act == 1) {
        lo = 0;
        hi = totM;
        return;
    }
    if ((act & (act - 1)) == 0) {
        int32_t sh = __builtin_ctz(static_cast<uint32_t>(act));
        int64_t ch = (((totM + act - 1) >> sh) + 31) & ~31LL;
        lo = static_cast<int64_t>(rel) * ch;
        hi = lo + ch;
        return;
    }
    lo = (rel == 0) ? 0 : (((static_cast<int64_t>(rel) * totM) / act + 31) & ~31LL);
    hi = (rel == act - 1) ? totM : (((static_cast<int64_t>(rel + 1) * totM) / act + 31) & ~31LL);
}

__aicore__ __attribute__((always_inline)) inline bool PeEmitMaskSlice(
    __gm__ uint8_t *gmDst, uintptr_t ubOff, int64_t totM,
    int32_t wid, int32_t wf, int32_t nw, uint8_t val, int32_t cap)
{
    if (totM <= 0 || wid < wf) {
        return false;
    }
    int32_t act = nw - wf;
    if (act <= 0) {
        return false;
    }
    int64_t lo = 0;
    int64_t hi = 0;
    PeCalcMaskBounds(totM, wid - wf, act, lo, hi);
    if (lo > totM) {
        lo = totM;
    }
    if (hi > totM) {
        hi = totM;
    }
    if (hi <= lo) {
        return false;
    }
    PeEmitMaskVec(gmDst, ubOff, lo, hi - lo, val, cap);
    return true;
}

#endif

}

#endif
