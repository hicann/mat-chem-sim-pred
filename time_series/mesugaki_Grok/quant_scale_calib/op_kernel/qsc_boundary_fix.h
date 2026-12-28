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

#include "qsc_bittree.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE void FixWordPitchDirectI8(
    const __ubuf__ uint32_t* xp, const __ubuf__ uint32_t* sp,
    const __ubuf__ int32_t* zpip, __ubuf__ int8_t* outp,
    uint32_t v, uint64_t w, uint32_t width, uint32_t mode,
    int32_t qmin, int32_t qmax, bool pitch128)
{
    uint32_t chBase = pitch128 ? ((v & 1U) << 6) : 0U;
    while (w != 0ULL) {
        uint32_t bit = Ctz64Fast(w);
        w &= (w - 1ULL);
        uint32_t ch = chBase + bit;
        if (ch >= width) {
            continue;
        }
        uint32_t idx = (v << 6) + bit;
        uint32_t xu = xp[idx];
        if ((xu & 0x7FFFFFFFU) > 0x7F800000U) {
            continue;
        }
        int32_t code = ExactBoundaryCodeInt(xu, sp[ch]);
        if (mode == 1U) {
            code += zpip[ch];
        }
        code = (code < qmin) ? qmin : ((code > qmax) ? qmax : code);
        outp[idx] = static_cast<int8_t>(code);
    }
}

QUANT_NOINLINE void FixBoundaryPitchTreeI8Cold(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    uint32_t scaleOff, uint32_t invOff, uint32_t preOff, uint32_t zpiOff,
    uint32_t nVecs, uint32_t width, uint32_t mode, int32_t qmin, int32_t qmax,
    bool hasTiny, bool pitch128, bool useTree)
{
    (void)invOff;
    (void)preOff;
    (void)hasTiny;
    const __ubuf__ uint64_t* bm = UbU64Dyn(bmOff);
    const __ubuf__ uint32_t* xp = UbU32Dyn(xOff);
    const __ubuf__ uint32_t* sp = UbU32Dyn(scaleOff);
    const __ubuf__ int32_t* zpip = UbI32Dyn(zpiOff);
    __ubuf__ int8_t* outp = UbI8Dyn(outOff);
    uint64_t actLo = 0ULL;
    uint64_t actHi = 0ULL;
    QscCollectBitTreeActiveWords(bm, btOff, nVecs, useTree, actLo, actHi);
    for (uint32_t half = 0U; half < 2U; ++half) {
        uint64_t act = (half == 0U) ? actLo : actHi;
        while (act != 0ULL) {
            uint32_t b = Ctz64Fast(act);
            act &= (act - 1ULL);
            uint32_t v = (half << 6) + b;
            FixWordPitchDirectI8(xp, sp, zpip, outp, v, bm[v], width, mode, qmin, qmax, pitch128);
        }
    }
}

QSC_INLINE void FixWordPackedDirectI8(
    const __ubuf__ uint32_t* xp, const __ubuf__ uint32_t* sp,
    const __ubuf__ int32_t* zpip, __ubuf__ int8_t* outp,
    uint32_t wi, uint64_t w, uint32_t N, uint32_t C,
    uint32_t mode, int32_t qmin, int32_t qmax, bool div64)
{
    while (w != 0ULL) {
        uint32_t bit = Ctz64Fast(w);
        w &= (w - 1ULL);
        uint32_t idx = (wi << 6) + bit;
        if (idx >= N) {
            break;
        }
        uint32_t xu = xp[idx];
        if ((xu & 0x7FFFFFFFU) > 0x7F800000U) {
            continue;
        }
        uint32_t ch = div64 ? (idx & (C - 1U)) : (idx % C);
        int32_t code = ExactBoundaryCodeInt(xu, sp[ch]);
        if (mode == 1U) {
            code += zpip[ch];
        }
        code = (code < qmin) ? qmin : ((code > qmax) ? qmax : code);
        outp[idx] = static_cast<int8_t>(code);
    }
}

QUANT_NOINLINE void FixBoundaryPackedDirectI8Cold(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    uint32_t scaleOff, uint32_t zpiOff,
    uint32_t N, uint32_t C, uint32_t mode, int32_t qmin, int32_t qmax, bool div64)
{
    uint32_t nWords = (N + 63U) >> 6;
    const __ubuf__ uint64_t* bm = UbU64Dyn(bmOff);
    const __ubuf__ uint32_t* xp = UbU32Dyn(xOff);
    const __ubuf__ uint32_t* sp = UbU32Dyn(scaleOff);
    const __ubuf__ int32_t* zpip = UbI32Dyn(zpiOff);
    __ubuf__ int8_t* outp = UbI8Dyn(outOff);
    uint64_t actLo = 0ULL;
    uint64_t actHi = 0ULL;
    QscCollectBitTreeActiveWords(bm, btOff, nWords, true, actLo, actHi);
    for (uint32_t half = 0U; half < 2U; ++half) {
        uint64_t act = (half == 0U) ? actLo : actHi;
        while (act != 0ULL) {
            uint32_t b = Ctz64Fast(act);
            act &= (act - 1ULL);
            uint32_t wi = (half << 6) + b;
            FixWordPackedDirectI8(xp, sp, zpip, outp, wi, bm[wi], N, C, mode, qmin, qmax, div64);
        }
    }
}

QUANT_NOINLINE void FixBoundaryWordMapR45(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    uint32_t scaleOff, uint32_t invOff, uint32_t preOff, uint32_t zpiOff,
    uint32_t nVecs, uint32_t width, uint32_t mode, int32_t qmin, int32_t qmax,
    bool hasTiny, bool pitch128, bool useTree)
{
    (void)invOff;
    (void)preOff;
    (void)hasTiny;
    (void)useTree;
    const __ubuf__ uint64_t* z = UbU64Dyn(btOff);
    const __ubuf__ uint32_t* bm = UbU32Dyn(bmOff);
    const __ubuf__ uint32_t* xp = UbU32Dyn(xOff);
    const __ubuf__ uint32_t* sp = UbU32Dyn(scaleOff);
    const __ubuf__ int32_t* zpip = UbI32Dyn(zpiOff);
    __ubuf__ int8_t* outp = UbI8Dyn(outOff);
    uint32_t n32 = nVecs << 1;
    for (uint32_t i = 0U; i < ((n32 + 63U) >> 6); ++i) {
        uint64_t hit = QscWordMapHitMask(z, i, n32);
        while (hit != 0ULL) {
            uint32_t j = (i << 6) + Ctz64Fast(hit);
            hit &= hit - 1ULL;
            uint64_t w = static_cast<uint64_t>(bm[j]) << ((j & 1U) << 5);
            FixWordPitchDirectI8(xp, sp, zpip, outp, j >> 1, w, width, mode, qmin, qmax, pitch128);
        }
    }
}

QUANT_NOINLINE void FixBoundaryWordMapPackedCold(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    uint32_t scaleOff, uint32_t zpiOff,
    uint32_t N, uint32_t C, uint32_t repsU, uint32_t mode, int32_t qmin, int32_t qmax)
{
    const __ubuf__ uint32_t* xp = UbU32Dyn(xOff);
    const __ubuf__ uint32_t* sp = UbU32Dyn(scaleOff);
    const __ubuf__ int32_t* zpip = UbI32Dyn(zpiOff);
    __ubuf__ int8_t* outp = UbI8Dyn(outOff);
    if (repsU <= 4U) {
        const __ubuf__ uint64_t* bm = UbU64Dyn(bmOff);
        for (uint32_t wi = 0U; wi < repsU; ++wi) {
            if (bm[wi] != 0ULL) {
                FixWordPackedDirectI8(xp, sp, zpip, outp, wi, bm[wi], N, C, mode, qmin, qmax, true);
            }
        }
        return;
    }
    const __ubuf__ uint64_t* z = UbU64Dyn(btOff);
    const __ubuf__ uint32_t* bm = UbU32Dyn(bmOff);
    uint32_t n32 = repsU << 1;
    for (uint32_t i = 0U; i < ((n32 + 63U) >> 6); ++i) {
        uint64_t hit = QscWordMapHitMask(z, i, n32);
        while (hit != 0ULL) {
            uint32_t j = (i << 6) + Ctz64Fast(hit);
            hit &= hit - 1ULL;
            uint64_t w = static_cast<uint64_t>(bm[j]) << ((j & 1U) << 5);
            FixWordPackedDirectI8(xp, sp, zpip, outp, j >> 1, w, N, C, mode, qmin, qmax, true);
        }
    }
}

QSC_INLINE int8_t QscClampToI8(int32_t code, int32_t qmin, int32_t qmax)
{
    code = (code < qmin) ? qmin : ((code > qmax) ? qmax : code);
    return static_cast<int8_t>(code);
}

QSC_INLINE void QscFixSymWordUbScale(
    const __ubuf__ uint32_t* xp, const __ubuf__ uint32_t* sp, __ubuf__ int8_t* outp,
    uint32_t v, uint32_t chBase, uint64_t w, int32_t qmin, int32_t qmax)
{
    for (; w != 0ULL; w &= (w - 1ULL)) {
        uint32_t bit = Ctz64Fast(w);
        uint32_t idx = (v << 6) + bit;
        uint32_t xu = xp[idx];
        if ((xu & 0x7FFFFFFFU) > 0x7F800000U) {
            continue;
        }
        int32_t code = ExactBoundaryCodeInt(xu, sp[chBase + bit], static_cast<int32_t>(outp[idx]));
        outp[idx] = QscClampToI8(code, qmin, qmax);
    }
}

template <bool UseMod>
QSC_INLINE void QscFixSymWordMapUbScale(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    uint32_t scaleOff, uint32_t nVecs, int32_t qmin, int32_t qmax, uint32_t modOrMask)
{
    const __ubuf__ uint64_t* z = UbU64Dyn(btOff);
    const __ubuf__ uint32_t* bm = UbU32Dyn(bmOff);
    const __ubuf__ uint32_t* xp = UbU32Dyn(xOff);
    const __ubuf__ uint32_t* sp = UbU32Dyn(scaleOff);
    __ubuf__ int8_t* outp = UbI8Dyn(outOff);
    uint32_t n32 = nVecs << 1;
    for (uint32_t i = 0U; i < ((n32 + 63U) >> 6); ++i) {
        uint64_t hit = QscWordMapHitMask(z, i, n32);
        while (hit != 0ULL) {
            uint32_t j = (i << 6) + Ctz64Fast(hit);
            hit &= hit - 1ULL;
            uint32_t v = j >> 1;
            uint32_t chBase = UseMod ? ((v % modOrMask) << 6) : ((v & modOrMask) << 6);
            uint64_t w = static_cast<uint64_t>(bm[j]) << ((j & 1U) << 5);
            QscFixSymWordUbScale(xp, sp, outp, v, chBase, w, qmin, qmax);
        }
    }
}

QUANT_NOINLINE void FixBoundary256Cold(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    uint32_t scaleOff, uint32_t nVecs, int32_t qmin, int32_t qmax, uint32_t chMask = 3U)
{
    QscFixSymWordMapUbScale<false>(xOff, outOff, bmOff, btOff, scaleOff, nVecs, qmin, qmax, chMask);
}

QUANT_NOINLINE void FixBoundary256FromUb(uint64_t pack)
{
    constexpr uint32_t OFF_SCALE = 0x2D500U;
    constexpr uint32_t OFF_SAVED = 0x2FF00U;
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(OFF_SAVED));
    uint64_t gsModeQ = svU[6];
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((gsModeQ >> 32) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((gsModeQ >> 40) & 0xFFULL));
    uint32_t xOff = static_cast<uint32_t>((pack & 0x3FFFULL) << 8);
    uint32_t outOff = static_cast<uint32_t>(((pack >> 14) & 0x3FFFULL) << 8);
    uint32_t pv = static_cast<uint32_t>((pack >> 28) & 1ULL);
    uint32_t chMask = ((pack >> 29) & 1ULL) ? 7U : 3U;
    uint32_t nVecs = static_cast<uint32_t>((pack >> 32) & 0xFFFFULL);
    FixBoundary256Cold(xOff, outOff, pv ? 0x2C700U : 0x2C300U, pv ? 0x2CC00U : 0x2CB00U,
                       OFF_SCALE, nVecs, qmin, qmax, chMask);
}

QSC_INLINE void QscFixContigWord(
    const __ubuf__ uint32_t* xp, __ubuf__ int8_t* outp,
    const __gm__ uint32_t* sPtr, const __gm__ int32_t* zPtr, uint32_t scTmpOff,
    uint32_t v, uint32_t cv, uint64_t w, int32_t qmin, int32_t qmax, bool isAsym, uint32_t& lastBlk)
{
    while (w != 0ULL) {
        uint32_t bit = Ctz64Fast(w);
        w &= (w - 1ULL);
        uint32_t idx = (v << 6) + bit;
        uint32_t xu = xp[idx];
        if ((xu & 0x7FFFFFFFU) > 0x7F800000U) {
            continue;
        }
        uint32_t ch = (cv << 6) + bit;
        uint32_t blk = ch & ~7U;
        if (blk != lastBlk) {
            if (lastBlk != ~0U) {
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
            }
            copy_gm_to_ubuf(UbU32Dyn(scTmpOff), const_cast<__gm__ uint32_t*>(sPtr + blk), 0, 1, 1, 0, 0);
            if (isAsym) {
                copy_gm_to_ubuf(UbI32Dyn(scTmpOff + 32U), const_cast<__gm__ int32_t*>(zPtr + blk), 0, 1, 1, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
            lastBlk = blk;
        }
        uint32_t su = UbU32Dyn(scTmpOff)[ch & 7U];
        int32_t zv = isAsym ? UbI32Dyn(scTmpOff + 32U)[ch & 7U] : 0;
        int32_t code = ExactBoundaryCodeInt(xu, su, static_cast<int32_t>(outp[idx]) - zv);
        code = isAsym ? (code + zv) : code;
        code = (code < qmin) ? qmin : ((code > qmax) ? qmax : code);
        outp[idx] = static_cast<int8_t>(code);
    }
}

QUANT_NOINLINE void FixBoundaryContigCold(
    uint32_t xOff, uint32_t outOff, uint32_t bmOff, uint32_t btOff,
    const __gm__ uint32_t* sPtr, const __gm__ int32_t* zPtr, uint32_t scTmpOff,
    uint32_t nVecs, uint32_t nVecC, uint32_t colVecOffset,
    int32_t qmin, int32_t qmax, bool isAsym)
{
    const __ubuf__ uint64_t* zMap = UbU64Dyn(btOff);
    const __ubuf__ uint32_t* bmWords = UbU32Dyn(bmOff);
    const __ubuf__ uint32_t* xBuf = UbU32Dyn(xOff);
    __ubuf__ int8_t* qBuf = UbI8Dyn(outOff);
    uint32_t lastBlk = ~0U;
    uint32_t totalHalf = nVecs << 1;
    uint32_t nWords64 = (totalHalf + 63U) >> 6;
    for (uint32_t wIdx = 0U; wIdx < nWords64; ++wIdx) {
        uint64_t hitMask = QscWordMapHitMask(zMap, wIdx, totalHalf);
        while (hitMask != 0ULL) {
            uint32_t halfIdx = (wIdx << 6) + Ctz64Fast(hitMask);
            hitMask &= hitMask - 1ULL;
            uint32_t vecIdx = halfIdx >> 1;
            uint64_t bitWord = static_cast<uint64_t>(bmWords[halfIdx]) << ((halfIdx & 1U) << 5);
            QscFixContigWord(xBuf, qBuf, sPtr, zPtr, scTmpOff, vecIdx, (colVecOffset + vecIdx) % nVecC,
                             bitWord, qmin, qmax, isAsym, lastBlk);
        }
    }
    if (lastBlk != ~0U) {
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
    }
}

template <bool IsAsym>
QSC_INLINE void QscFixBoundaryRowFromUbImpl(uint64_t pack)
{
    constexpr uint32_t OFF_SCTMP = 0x2EC00U;
    constexpr uint32_t OFF_SAVED = IsAsym ? 0x2F400U : 0x2ED00U;
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(OFF_SAVED));
    const __gm__ uint32_t* sPtrU = reinterpret_cast<const __gm__ uint32_t*>(svU[1]);
    const __gm__ int32_t* zPtr = IsAsym ? reinterpret_cast<const __gm__ int32_t*>(svU[2]) : nullptr;
    uint32_t nVecC = static_cast<uint32_t>(svU[4] >> 38);
    uint64_t cfg = svU[5];
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((cfg >> 8) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((cfg >> 16) & 0xFFULL));
    uint32_t pv = static_cast<uint32_t>(pack & 1U);
    uint32_t nVecs = static_cast<uint32_t>((pack >> 4) & 0xFFFFU);
    uint32_t xOff = pv ? 0x08000U : 0x00000U;
    uint32_t outOff = IsAsym ? (pv ? 0x1A000U : 0x18000U) : (pv ? 0x2A000U : 0x28000U);
    uint32_t bmOff = pv ? 0x2C400U : 0x2C000U;
    uint32_t btOff = pv ? 0x2C900U : 0x2C800U;
    if constexpr (!IsAsym) {
        if (nVecC <= 64U) {
            QscFixSymWordMapUbScale<true>(xOff, outOff, bmOff, btOff, 0x24000U, nVecs, qmin, qmax, nVecC);
            return;
        }
    }
    FixBoundaryContigCold(xOff, outOff, bmOff, btOff, sPtrU, zPtr, OFF_SCTMP, nVecs, nVecC, 0U, qmin, qmax, IsAsym);
}

QUANT_NOINLINE void FixBoundaryRowSymFromUb(uint64_t pack) { QscFixBoundaryRowFromUbImpl<false>(pack); }
QUANT_NOINLINE void FixBoundaryRowAsymFromUb(uint64_t pack) { QscFixBoundaryRowFromUbImpl<true>(pack); }

}  // namespace QuantV4
#endif
