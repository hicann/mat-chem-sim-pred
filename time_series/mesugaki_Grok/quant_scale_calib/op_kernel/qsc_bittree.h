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

#include "qsc_reduce_sort.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE void EmitZeroPadBm(uint32_t bmOff, uint32_t nWords, uint32_t targetWords)
{
    if (nWords >= targetWords) {
        return;
    }
    uint32_t bStart = (nWords >> 5) << 8;
    uint32_t wInVec = nWords & 31U;
    if (wInVec > 0U) {
        uint32_t u32Used = wInVec << 1;
        set_vector_mask(0ULL, ~((1ULL << u32Used) - 1ULL));
        vector_dup(UbU32Dyn(bmOff + bStart), 0U, 1, 1, 1, 8, 0);
        SetFullMask();
        bStart += 256U;
    }
    uint32_t tBytes = targetWords << 3;
    if (bStart < tBytes) {
        uint8_t zReps = static_cast<uint8_t>((tBytes - bStart) >> 8);
        vector_dup(UbU32Dyn(bmOff + bStart), 0U, zReps, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscReduceBitTreeTail(uint32_t btOff)
{
    set_vector_mask(0ULL, ~0ULL);
    vor(UbU16Dyn(btOff + 768U), UbU16Dyn(btOff + 512U), UbU16Dyn(btOff + 640U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vor(UbU16Dyn(btOff + 896U), UbU16Dyn(btOff + 768U), UbU16Dyn(btOff + 832U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vor(UbU16Dyn(btOff + 960U), UbU16Dyn(btOff + 896U), UbU16Dyn(btOff + 928U), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
}

QSC_INLINE void QscConvertEmitBitTree128(
    uint32_t w1Off, uint32_t w2Off, uint32_t outOff, uint32_t bmOff, uint32_t btOff)
{
    vconv_f322f16r(UbF16Dyn(w2Off), UbF32Dyn(w1Off), 32, 1, 1, 4, 8);
    vor(UbU16Dyn(btOff), UbU16Dyn(bmOff), UbU16Dyn(bmOff + 512U), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16Dyn(w2Off + 4096U), UbF32Dyn(w1Off + 8192U), 32, 1, 1, 4, 8);
    vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w2Off), 16, 1, 1, 4, 8);
    vor(UbU16Dyn(btOff + 512U), UbU16Dyn(btOff), UbU16Dyn(btOff + 256U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16Dyn(w2Off + 8192U), UbF32Dyn(w1Off + 16384U), 32, 1, 1, 4, 8);
    vconv_f162s8z(UbI8Dyn(outOff + 2048U), UbF16Dyn(w2Off + 4096U), 16, 1, 1, 4, 8);
    set_vector_mask(0ULL, ~0ULL);
    vor(UbU16Dyn(btOff + 768U), UbU16Dyn(btOff + 512U), UbU16Dyn(btOff + 640U), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16Dyn(w2Off + 12288U), UbF32Dyn(w1Off + 24576U), 32, 1, 1, 4, 8);
    vconv_f162s8z(UbI8Dyn(outOff + 4096U), UbF16Dyn(w2Off + 8192U), 16, 1, 1, 4, 8);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vor(UbU16Dyn(btOff + 896U), UbU16Dyn(btOff + 768U), UbU16Dyn(btOff + 832U), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8Dyn(outOff + 6144U), UbF16Dyn(w2Off + 12288U), 16, 1, 1, 4, 8);
    set_vector_mask(0ULL, 0xFFFFULL);
    vor(UbU16Dyn(btOff + 960U), UbU16Dyn(btOff + 896U), UbU16Dyn(btOff + 928U), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
}

QSC_INLINE void ConvertAndEmitBitTreeFast(
    uint32_t w1Off, uint32_t w2Off, uint32_t outOff,
    uint32_t bmOff, uint32_t btOff, uint32_t nWords, uint8_t reps, uint8_t reps16, uint32_t evtId)
{
    if (nWords == 128U) {
        QscConvertEmitBitTree128(w1Off, w2Off, outOff, bmOff, btOff);
    } else if (nWords <= 4U) {
        vconv_f322f16r(UbF16Dyn(w2Off), UbF32Dyn(w1Off), reps, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w2Off), reps16, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    } else {
        EmitZeroPadBm(bmOff, nWords, 128U);
        vconv_f322f16r(UbF16Dyn(w2Off), UbF32Dyn(w1Off), reps, 1, 1, 4, 8);
        vor(UbU16Dyn(btOff), UbU16Dyn(bmOff), UbU16Dyn(bmOff + 512U), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w2Off), reps16, 1, 1, 4, 8);
        vor(UbU16Dyn(btOff + 512U), UbU16Dyn(btOff), UbU16Dyn(btOff + 256U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        QscReduceBitTreeTail(btOff);
        pipe_barrier(PIPE_V);
    }
    if (evtId == 2U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    } else if (evtId == 3U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
}

QSC_INLINE uint64_t QscReadBitTreePayload(uint32_t bmOff, uint32_t btOff, uint32_t nWords)
{
    if (nWords <= 4U) {
        const __ubuf__ uint64_t* bm = UbU64Dyn(bmOff);
        uint64_t acc = bm[0];
        for (uint32_t i = 1U; i < nWords; ++i) {
            acc |= bm[i];
        }
        return acc;
    }
    const __ubuf__ uint64_t* b4 = UbU64Dyn(btOff + 960U);
    return (b4[0] | b4[1]) | (b4[2] | b4[3]);
}

QSC_INLINE uint64_t ReadBitTreeFastEvt(uint32_t bmOff, uint32_t btOff, uint32_t nWords, uint32_t evtId)
{
    if (evtId == 2U) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    } else if (evtId == 3U) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    } else {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    return QscReadBitTreePayload(bmOff, btOff, nWords);
}

QSC_INLINE void EmitBitTree128(uint32_t bmOff, uint32_t btOff)
{
    vor(UbU16Dyn(btOff), UbU16Dyn(bmOff), UbU16Dyn(bmOff + 512U), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16Dyn(btOff + 512U), UbU16Dyn(btOff), UbU16Dyn(btOff + 256U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    QscReduceBitTreeTail(btOff);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

QSC_INLINE void EmitAnyBitGeneric(uint32_t bmOff, uint32_t btOff, uint32_t nWords)
{
    if (nWords <= 4U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        return;
    }
    EmitZeroPadBm(bmOff, nWords, 128U);
    EmitBitTree128(bmOff, btOff);
}

QSC_INLINE uint64_t ReadAnyBitGeneric(uint32_t bmOff, uint32_t btOff, uint32_t nWords)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return QscReadBitTreePayload(bmOff, btOff, nWords);
}

QSC_INLINE uint64_t ReadBitTree128(uint32_t btOff)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* b4 = UbU64Dyn(btOff + 960U);
    return b4[0] | b4[1] | b4[2] | b4[3];
}

QSC_INLINE void ConvertAndEmitWordMapR45(
    uint32_t w1Off, uint32_t w2Off, uint32_t outOff,
    uint32_t bmOff, uint32_t btOff, uint32_t nWords, uint8_t reps, uint8_t reps16, uint32_t evtId)
{
    vconv_f322f16r(UbF16Dyn(w2Off), UbF32Dyn(w1Off), reps, 1, 1, 4, 8);
    vcmpvs_eq(UbU8Dyn(btOff), UbI32Dyn(bmOff), 0, static_cast<uint8_t>((nWords + 31U) >> 5), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w2Off), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    if (evtId == 2U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    }
}

QSC_INLINE uint64_t ReadWordMapR45(uint32_t bmOff, uint32_t btOff, uint32_t nWords, uint32_t evtId)
{
    (void)bmOff;
    if (evtId == 2U) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    } else {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    }
    const __ubuf__ uint64_t* z = UbU64Dyn(btOff);
    uint32_t n = nWords << 1;
    uint64_t hit = 0ULL;
    for (uint32_t i = 0U; i < ((n + 63U) >> 6); ++i) {
        uint32_t remain = n - (i << 6);
        uint64_t mask = (remain >= 64U) ? ~0ULL : ((1ULL << remain) - 1ULL);
        hit |= (~z[i]) & mask;
    }
    return hit;
}

QSC_INLINE uint64_t QscWordMapHitMask(const __ubuf__ uint64_t* z, uint32_t i, uint32_t n32)
{
    uint32_t remain = n32 - (i << 6);
    uint64_t valid = (remain >= 64U) ? ~0ULL : ((1ULL << remain) - 1ULL);
    return (~z[i]) & valid;
}

QSC_INLINE void QscCollectBitTreeFlat(
    const __ubuf__ uint64_t* bm, uint32_t nWords, uint64_t& actLo, uint64_t& actHi)
{
    for (uint32_t wi = 0U; wi < nWords; ++wi) {
        if (bm[wi] == 0ULL) {
            continue;
        }
        if (wi < 64U) {
            actLo |= (1ULL << wi);
        } else {
            actHi |= (1ULL << (wi - 64U));
        }
    }
}

QSC_INLINE void QscCollectBitTreeSub32(
    const __ubuf__ uint64_t* bm, uint32_t btOff, uint32_t nWords, uint64_t& actLo)
{
    const __ubuf__ uint64_t* b2 = UbU64Dyn(btOff + 768U);
    const __ubuf__ uint64_t* b3 = UbU64Dyn(btOff + 896U);
    const __ubuf__ uint64_t* b4 = UbU64Dyn(btOff + 960U);
    for (uint32_t i2 = 0U; i2 < 16U; ++i2) {
        if (b4[i2 & 3U] == 0ULL || b3[i2 & 7U] == 0ULL || b2[i2] == 0ULL) {
            continue;
        }
        if (i2 < nWords && bm[i2] != 0ULL) {
            actLo |= (1ULL << i2);
        }
        uint32_t w1i = i2 + 16U;
        if (w1i < nWords && bm[w1i] != 0ULL) {
            actLo |= (1ULL << w1i);
        }
    }
}

QSC_INLINE void QscCollectBitTreeLeaf(
    const __ubuf__ uint64_t* bm, uint32_t btOff, uint32_t nWords, uint32_t i2,
    uint64_t& actLo, uint64_t& actHi)
{
    const __ubuf__ uint64_t* b0 = UbU64Dyn(btOff);
    const __ubuf__ uint64_t* b1 = UbU64Dyn(btOff + 512U);
    for (uint32_t s1 = 0U; s1 < 2U; ++s1) {
        uint32_t i1 = i2 + (s1 << 4);
        if (b1[i1] == 0ULL) {
            continue;
        }
        for (uint32_t s0 = 0U; s0 < 2U; ++s0) {
            uint32_t i0 = i1 + (s0 << 5);
            if (b0[i0] == 0ULL) {
                continue;
            }
            if (i0 < nWords && bm[i0] != 0ULL) {
                actLo |= (1ULL << i0);
            }
            uint32_t w1i = i0 + 64U;
            if (w1i < nWords && bm[w1i] != 0ULL) {
                actHi |= (1ULL << i0);
            }
        }
    }
}

QSC_INLINE void QscCollectBitTreeActiveWords(
    const __ubuf__ uint64_t* bm, uint32_t btOff, uint32_t nWords, bool useTree,
    uint64_t& actLo, uint64_t& actHi)
{
    actLo = 0ULL;
    actHi = 0ULL;
    if (!useTree || nWords <= 4U) {
        QscCollectBitTreeFlat(bm, nWords, actLo, actHi);
        return;
    }
    if (nWords <= 32U) {
        QscCollectBitTreeSub32(bm, btOff, nWords, actLo);
        return;
    }
    const __ubuf__ uint64_t* b2 = UbU64Dyn(btOff + 768U);
    const __ubuf__ uint64_t* b3 = UbU64Dyn(btOff + 896U);
    const __ubuf__ uint64_t* b4 = UbU64Dyn(btOff + 960U);
    for (uint32_t i2 = 0U; i2 < 16U; ++i2) {
        if (b4[i2 & 3U] == 0ULL || b3[i2 & 7U] == 0ULL || b2[i2] == 0ULL) {
            continue;
        }
        QscCollectBitTreeLeaf(bm, btOff, nWords, i2, actLo, actHi);
    }
}

}  // namespace QuantV4
#endif
