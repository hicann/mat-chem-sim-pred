/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_TIES_H
#define KUNIT_EC_TIES_H

#include "kunit_ec_vec_base.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline uint64_t EcAnyMaskBits(__ubuf__ const uint64_t* e64, int32_t k)
{
    int32_t fw = k >> 6;
    uint64_t rmask = ((k & 63) != 0) ? ((1ULL << (k & 63)) - 1ULL) : 0ULL;
    uint64_t any = 0ULL;
    for (int32_t w = 0; w < fw; ++w) {
        any |= e64[w];
    }
    if (rmask != 0ULL) {
        any |= (e64[fw] & rmask);
    }
    return any;
}

__aicore__ inline bool EcSortRunByDst(
    __ubuf__ int32_t* dArr, __ubuf__ uint32_t* ord, int32_t q, int32_t r)
{
    bool changed = false;
    for (int32_t i = q + 1; i < r; ++i) {
        int32_t dk = dArr[i];
        uint32_t ok = ord[i];
        int32_t j = i - 1;
        bool needMove = (dArr[j] > dk) || (dArr[j] == dk && ord[j] > ok);
        if (!needMove) {
            continue;
        }
        changed = true;
        while (j >= q) {
            bool gt = (dArr[j] > dk) || (dArr[j] == dk && ord[j] > ok);
            if (!gt) {
                break;
            }
            dArr[j + 1] = dArr[j];
            ord[j + 1] = ord[j];
            --j;
        }
        dArr[j + 1] = dk;
        ord[j + 1] = ok;
    }
    return changed;
}

__aicore__ inline void EcSortAllBySrcDst(
    __ubuf__ int32_t* os, __ubuf__ int32_t* od, __ubuf__ uint32_t* ord, int32_t k)
{
    for (int32_t i = 1; i < k; ++i) {
        int32_t sk = os[i];
        int32_t dk = od[i];
        uint32_t ok = ord[i];
        int32_t j = i - 1;
        while (j >= 0) {
            bool gt = (os[j] > sk) || (os[j] == sk && od[j] > dk) ||
                      (os[j] == sk && od[j] == dk && ord[j] > ok);
            if (!gt) {
                break;
            }
            os[j + 1] = os[j];
            od[j + 1] = od[j];
            ord[j + 1] = ord[j];
            --j;
        }
        os[j + 1] = sk;
        od[j + 1] = dk;
        ord[j + 1] = ok;
    }
}

__aicore__ inline void EcScanAndSortBadRuns(
    __ubuf__ const uint64_t* b64, __ubuf__ int32_t* sortedS, __ubuf__ int32_t* sortedD,
    __ubuf__ uint32_t* ord, int32_t k)
{
    int32_t fw = k >> 6;
    int32_t remBits = k & 63;
    int32_t nwords = (k + 63) >> 6;
    for (int32_t w = 0; w < nwords; ++w) {
        uint64_t bits = b64[w];
        if (w == fw && remBits > 0) {
            bits &= ((1ULL << remBits) - 1ULL);
        }
        while (bits != 0ULL) {
            int32_t pos = (w << 6) + __builtin_ctzll(bits);
            int32_t sv = sortedS[pos];
            int32_t q = pos - 1;
            while (q > 0 && sortedS[q - 1] == sv) { --q; }
            int32_t r = pos + 1;
            while (r < k && sortedS[r] == sv) { ++r; }
            EcSortRunByDst(sortedD, ord, q, r);
            int32_t nextB = r - (w << 6);
            if (nextB >= 64) {
                w = (r >> 6) - 1;
                break;
            }
            bits &= (~0ULL << nextB);
        }
    }
}

template <int32_t N>
__aicore__ inline void EcFixTiesLargeNodes(
    __ubuf__ int32_t* sortedS, __ubuf__ int32_t* sortedD, __ubuf__ uint32_t* ord,
    __ubuf__ float* sFPad, __ubuf__ float* dFPad, __ubuf__ float* prevS, __ubuf__ float* prevD,
    __ubuf__ uint32_t* idx4, __ubuf__ uint8_t* maskS, __ubuf__ uint8_t* maskD, __ubuf__ uint8_t* maskBad,
    int32_t k, bool needPrevDUpdated)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    __ubuf__ float* sF = sFPad + 8;
    __ubuf__ float* dF = dFPad + 8;
    float negOne = -1.0f;
    EcMaskCount(8);
    vector_dup(sFPad, negOne, 1, 1, 1, 8, 0);
    vector_dup(dFPad, negOne, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    vconv_s322f32(sF, sortedS, kRep, 1, 1, 8, 8);
    vconv_s322f32(dF, sortedD, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t sb = static_cast<uint32_t>(reinterpret_cast<uint64_t>(sFPad)) + 28u;
    uint32_t db = static_cast<uint32_t>(reinterpret_cast<uint64_t>(dFPad)) + 28u;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(prevS), idx4, sb, 8, kRep);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(prevD), idx4, db, 8, kRep);
    pipe_barrier(PIPE_V);
    vcmpv_eq(maskS, sF, prevS, kRep, 1, 1, 1, 8, 8, 8);
    vcmpv_lt(maskD, dF, prevD, kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(maskBad),
         reinterpret_cast<__ubuf__ uint16_t*>(maskS),
         reinterpret_cast<__ubuf__ uint16_t*>(maskD), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    __ubuf__ const uint64_t* b64 = reinterpret_cast<__ubuf__ const uint64_t*>(maskBad);
    if (EcAnyMaskBits(b64, k) == 0ULL) {
        return;
    }
    EcScanAndSortBadRuns(b64, sortedS, sortedD, ord, k);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    if (needPrevDUpdated) {
        vconv_s322f32(dF, sortedD, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(prevD), idx4, db, 8, kRep);
        pipe_barrier(PIPE_V);
    }
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcBuildMaskFirst(
    const EcBaseLayout& l, __ubuf__ uint8_t* maskFirst,
    __ubuf__ uint8_t* maskS, __ubuf__ uint8_t* maskD, __ubuf__ uint8_t* maskNew, int32_t k)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    if constexpr (!LARGE_NODES) {
        uint32_t spAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.scoresPad)) + 28u;
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA), l.idx4, spAddr, 8, kRep);
        pipe_barrier(PIPE_V);
        vcmpv_ne(maskFirst, l.scores, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    __ubuf__ int32_t* sortedS = reinterpret_cast<__ubuf__ int32_t*>(l.sf);
    __ubuf__ int32_t* sortedD = reinterpret_cast<__ubuf__ int32_t*>(l.tf);
    __ubuf__ uint32_t* ordByte = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(ordByte),
          reinterpret_cast<__ubuf__ int32_t*>(l.ord), 4, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sortedS), ordByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, kRep);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sortedD), ordByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, kRep);
    pipe_barrier(PIPE_V);
    __ubuf__ float* sFPad = reinterpret_cast<__ubuf__ float*>(l.s);
    __ubuf__ float* dFPad = reinterpret_cast<__ubuf__ float*>(l.t);
    EcFixTiesLargeNodes<N>(sortedS, sortedD, l.ord, sFPad, dFPad, l.bufA, l.bufB,
                           l.idx4, maskS, maskD, maskNew, k, true);
    vcmpv_ne(maskS, sFPad + 8, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
    vcmpv_ne(maskD, dFPad + 8, l.bufB, kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(maskFirst),
        reinterpret_cast<__ubuf__ uint16_t*>(maskS),
        reinterpret_cast<__ubuf__ uint16_t*>(maskD), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcExtractScoreEqIfLarge(
    const EcBaseLayout& l, __ubuf__ float* props, __ubuf__ uint8_t* maskEq)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    EcExtractIdx<N>(l.ord, props);
    if constexpr (LARGE_NODES) {
        EcExtractVal<N>(l.scores, props);
        pipe_barrier(PIPE_V);
        uint32_t spAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.scoresPad)) + 28u;
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA), l.idx4, spAddr, 8, kRep);
        pipe_barrier(PIPE_V);
        vcmpv_eq(maskEq, l.scores, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    } else {
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline bool EcFixTieRunOrdIndirect(
    __ubuf__ const int32_t* t, __ubuf__ uint32_t* ord, int32_t q, int32_t r)
{
    bool changed = false;
    for (int32_t i = q + 1; i < r; ++i) {
        uint32_t ok = ord[i];
        int32_t dk = t[ok];
        int32_t j = i - 1;
        uint32_t oj = ord[j];
        int32_t dj = t[oj];
        if (dj > dk || (dj == dk && oj > ok)) {
            changed = true;
            while (j >= q && (t[ord[j]] > dk || (t[ord[j]] == dk && ord[j] > ok))) {
                ord[j + 1] = ord[j];
                --j;
            }
            ord[j + 1] = ok;
        }
    }
    return changed;
}

__aicore__ inline void EcScanTieRunsIndirect(
    const EcBaseLayout& l, __ubuf__ const uint64_t* e64, int32_t k)
{
    int32_t fw = k >> 6;
    int32_t remBits = k & 63;
    int32_t nwords = (k + 63) >> 6;
    bool changed = false;
    for (int32_t w = 0; w < nwords; ++w) {
        uint64_t bits = e64[w];
        if (w == fw && remBits > 0) {
            bits &= ((1ULL << remBits) - 1ULL);
        }
        while (bits != 0ULL) {
            int32_t pos = (w << 6) + __builtin_ctzll(bits);
            int32_t sv = l.s[l.ord[pos]];
            int32_t q = pos - 1;
            while (q > 0 && l.s[l.ord[q - 1]] == sv) { --q; }
            int32_t r = pos + 1;
            while (r < k && l.s[l.ord[r]] == sv) { ++r; }
            if (EcFixTieRunOrdIndirect(l.t, l.ord, q, r)) {
                changed = true;
            }
            int32_t nextB = r - (w << 6);
            if (nextB >= 64) {
                w = (r >> 6) - 1;
                break;
            }
            bits &= (~0ULL << nextB);
        }
    }
    if (changed) {
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    }
}

template <int32_t N>
__aicore__ inline bool EcUniqueScoresTieFix(
    const EcBaseLayout& l, __ubuf__ uint8_t* maskEq, int32_t k, int32_t nodes)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    uint32_t spAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.scoresPad)) + 28u;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA), l.idx4, spAddr, 8, kRep);
    pipe_barrier(PIPE_V);
    vcmpv_eq(maskEq, l.scores, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (nodes <= 4194304) {
        EcScanTieRunsIndirect(l, reinterpret_cast<__ubuf__ const uint64_t*>(maskEq), k);
        return false;
    }
    __ubuf__ int32_t* os = reinterpret_cast<__ubuf__ int32_t*>(l.sf);
    __ubuf__ int32_t* od = reinterpret_cast<__ubuf__ int32_t*>(l.tf);
    __ubuf__ uint32_t* tmpByte = reinterpret_cast<__ubuf__ uint32_t*>(l.bufB);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(tmpByte),
          reinterpret_cast<__ubuf__ int32_t*>(l.ord), 4, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    EcMaskCount(k);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(os), tmpByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(od), tmpByte,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, 1);
    EcMaskNormAll();
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    EcSortAllBySrcDst(os, od, l.ord, k);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    return true;
}

__aicore__ inline void EcCopyD8RangeOut(
    __ubuf__ const uint32_t* ord, __ubuf__ const float* aa, __ubuf__ float* oo, int32_t q, int32_t r)
{
    for (int32_t i = q; i < r; ++i) {
        int32_t p = static_cast<int32_t>(ord[i]);
        for (int32_t c = 0; c < 8; ++c) {
            oo[i * 8 + c] = aa[p * 8 + c];
        }
    }
}

__aicore__ inline bool EcD8TieFixFallback(
    __ubuf__ const uint64_t* e64, __ubuf__ int32_t* os, __ubuf__ int32_t* od,
    __ubuf__ uint32_t* ord, __ubuf__ float* aa, __ubuf__ float* oo, int32_t k, int32_t nodes)
{
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (nodes > 4194304) {
        EcSortAllBySrcDst(os, od, ord, k);
        EcCopyD8RangeOut(ord, aa, oo, 0, k);
        return true;
    }
    bool patched = false;
    int32_t fw = k >> 6;
    uint64_t rmask = ((k & 63) != 0) ? ((1ULL << (k & 63)) - 1ULL) : 0ULL;
    int32_t nwords = (k + 63) >> 6;
    for (int32_t w = 0; w < nwords; ++w) {
        uint64_t bits = e64[w];
        if (w == fw && rmask != 0ULL) {
            bits &= rmask;
        }
        while (bits != 0ULL) {
            int32_t pos = (w << 6) + __builtin_ctzll(bits);
            int32_t sv = os[pos];
            int32_t q = pos - 1;
            while (q > 0 && os[q - 1] == sv) { --q; }
            int32_t r = pos + 1;
            while (r < k && os[r] == sv) { ++r; }
            if (EcSortRunByDst(od, ord, q, r)) {
                patched = true;
                EcCopyD8RangeOut(ord, aa, oo, q, r);
            }
            int32_t nextB = r - (w << 6);
            if (nextB >= 64) {
                w = (r >> 6) - 1;
                break;
            }
            bits &= (~0ULL << nextB);
        }
    }
    return patched;
}

#endif

}

#endif
