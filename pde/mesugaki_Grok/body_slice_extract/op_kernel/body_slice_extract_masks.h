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

#include "body_slice_extract_dma.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline uint32_t MaskWord32(
    uint32_t waveMis, uint32_t S2, uint32_t wk)
{
    uint32_t loB = wk << 5;
    uint32_t hiB = loB + 32u;
    uint32_t a = (waveMis > loB) ? waveMis : loB;
    uint32_t e = (waveMis + S2 < hiB) ? (waveMis + S2) : hiB;
    if (e <= a) {
        return 0u;
    }
    uint32_t len = e - a;
    return ((len == 32u) ? 0xFFFFFFFFu : ((1u << len) - 1u)) << (a - loB);
}

static __aicore__ __attribute__((always_inline)) inline void FillMaskPhase12B(
    uint32_t ubOff, uint32_t reps, int32_t a, int32_t b, int32_t c)
{
    if (reps == 0u) {
        return;
    }
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubOff), a, static_cast<uint8_t>(reps), 1, 1, 24, 8);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubOff), b, static_cast<uint8_t>(reps), 1, 1, 24, 8);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubOff), c, static_cast<uint8_t>(reps), 1, 1, 24, 8);
}

static __aicore__ __attribute__((always_inline)) inline void FillMaskPattern12B(
    uint32_t ubMask, uint32_t maskReps, uint32_t w0, uint32_t w1, uint32_t w2)
{
    int32_t i0 = static_cast<int32_t>(w0);
    int32_t i1 = static_cast<int32_t>(w1);
    int32_t i2 = static_cast<int32_t>(w2);
    FillMaskPhase12B(ubMask, ((maskReps + 2u) * 21846u) >> 16, i0, i1, i2);
    FillMaskPhase12B(ubMask + 256u, ((maskReps + 1u) * 21846u) >> 16, i1, i2, i0);
    FillMaskPhase12B(ubMask + 512u, (maskReps * 21846u) >> 16, i2, i0, i1);
    pipe_barrier(PIPE_V);
}

template <bool BarrierMid = false, bool ResetMask = false>
static __aicore__ __attribute__((always_inline)) inline void FillMaskPattern8B(
    uint32_t ubMask, uint32_t maskReps, uint32_t wLo, uint32_t wHi)
{
    set_vector_mask(0ULL, 0x5555555555555555ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(wLo),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    if constexpr (BarrierMid) {
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(wHi),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    if constexpr (ResetMask) {
        set_vector_mask(~0ULL, ~0ULL);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void FillMaskPattern16B(
    uint32_t ubMask, uint32_t maskReps, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    set_vector_mask(0ULL, 0x1111111111111111ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(w0),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    set_vector_mask(0ULL, 0x2222222222222222ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(w1),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    set_vector_mask(0ULL, 0x4444444444444444ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(w2),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    set_vector_mask(0ULL, 0x8888888888888888ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(w3),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void FillMaskPatternSmallB(
    uint32_t ubMask, uint32_t maskReps, uint32_t rowMaskBytes, uint32_t w0)
{
    uint32_t w = w0;
    if (rowMaskBytes == 2u) {
        uint32_t m16 = w0 & 0xFFFFu;
        w = m16 | (m16 << 16);
    } else if (rowMaskBytes == 1u) {
        uint32_t m8 = w0 & 0xFFu;
        w = m8 | (m8 << 8) | (m8 << 16) | (m8 << 24);
    }
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ubMask), static_cast<int32_t>(w),
               static_cast<uint8_t>(maskReps), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void BuildShiftedMaskScalar32(
    uint32_t ubMask, uint32_t maxRows, uint32_t rowMaskBytes, uint32_t waveMis, uint32_t S2)
{
    uint32_t nW = rowMaskBytes >> 2;
    __ubuf__ uint32_t* m32 = reinterpret_cast<__ubuf__ uint32_t*>(ubMask);
    uint32_t pos = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < maxRows; ++r) {
#pragma clang loop unroll(disable)
        for (uint32_t wk = 0u; wk < nW; ++wk) {
            m32[pos++] = MaskWord32(waveMis, S2, wk);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline uint8_t ShiftedMaskByte(
    uint32_t waveMis, uint32_t S2, uint32_t bk)
{
    uint32_t loB = bk << 3;
    uint32_t hiB = loB + 8u;
    uint32_t a = (waveMis > loB) ? waveMis : loB;
    uint32_t e = (waveMis + S2 < hiB) ? (waveMis + S2) : hiB;
    if (e <= a) {
        return 0u;
    }
    uint32_t len = e - a;
    return static_cast<uint8_t>(((len == 8u) ? 0xFFu : ((1u << len) - 1u)) << (a - loB));
}

static __aicore__ __attribute__((always_inline)) inline void BuildShiftedMaskScalar8(
    uint32_t ubMask, uint32_t maxRows, uint32_t rowMaskBytes, uint32_t waveMis, uint32_t S2)
{
    __ubuf__ uint8_t* m8 = reinterpret_cast<__ubuf__ uint8_t*>(ubMask);
    uint32_t pos = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < maxRows; ++r) {
#pragma clang loop unroll(disable)
        for (uint32_t bk = 0u; bk < rowMaskBytes; ++bk) {
            m8[pos++] = ShiftedMaskByte(waveMis, S2, bk);
        }
    }
}

static __attribute__((noinline)) __aicore__ void BuildShiftedMaskUb(
    uint32_t ubMask, uint32_t maxRows, uint32_t D2, uint32_t S2, uint32_t waveMis)
{
    uint32_t rowMaskBytes = D2 >> 3;
    uint32_t maskReps = (Align32(maxRows * rowMaskBytes) + 255u) >> 8;
    maskReps = (maskReps == 0u) ? 1u : maskReps;
    set_mask_norm();
    if (rowMaskBytes == 8u) {
        uint64_t m64 = (S2 == 64u ? ~0ULL : ((1ULL << S2) - 1ULL)) << waveMis;
        FillMaskPattern8B(ubMask, maskReps, static_cast<uint32_t>(m64 & 0xFFFFFFFFULL), static_cast<uint32_t>(m64 >> 32));
        return;
    }
    if (rowMaskBytes == 12u) {
        FillMaskPattern12B(ubMask, maskReps, MaskWord32(waveMis, S2, 0u), MaskWord32(waveMis, S2, 1u), MaskWord32(waveMis, S2, 2u));
        return;
    }
    if (rowMaskBytes == 16u) {
        FillMaskPattern16B(ubMask, maskReps, MaskWord32(waveMis, S2, 0u), MaskWord32(waveMis, S2, 1u),
                           MaskWord32(waveMis, S2, 2u), MaskWord32(waveMis, S2, 3u));
        return;
    }
    if (rowMaskBytes == 4u || rowMaskBytes == 2u || rowMaskBytes == 1u) {
        uint32_t lim = rowMaskBytes << 3;
        uint32_t raw = (S2 == lim ? ((lim == 32u) ? 0xFFFFFFFFu : ((1u << lim) - 1u)) : ((1u << S2) - 1u)) << waveMis;
        FillMaskPatternSmallB(ubMask, maskReps, rowMaskBytes, raw);
        return;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if ((rowMaskBytes & 3u) == 0u) {
        BuildShiftedMaskScalar32(ubMask, maxRows, rowMaskBytes, waveMis, S2);
    } else {
        BuildShiftedMaskScalar8(ubMask, maxRows, rowMaskBytes, waveMis, S2);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

struct StridedMaskWords {
    uint32_t w[8];
};

static __aicore__ __attribute__((always_inline)) inline void CollectStridedMaskWords(
    StridedMaskWords& mw, uint32_t S2, uint32_t szU, uint32_t tzU)
{
    for (uint32_t i = 0u; i < 8u; ++i) {
        mw.w[i] = 0u;
    }
    uint32_t col = szU;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < S2; ++k) {
        uint32_t wi = col >> 5;
        mw.w[(wi < 7u) ? wi : 7u] |= (1u << (col & 31u));
        col += tzU;
    }
}

static __aicore__ __attribute__((always_inline)) inline void BuildStridedMaskScalar8(
    uint32_t ubMask, uint32_t maxRows, uint32_t rowMaskBytes, const StridedMaskWords& mw)
{
    __ubuf__ uint8_t* m8 = reinterpret_cast<__ubuf__ uint8_t*>(ubMask);
    uint32_t pos = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < maxRows; ++r) {
#pragma clang loop unroll(disable)
        for (uint32_t bk = 0u; bk < rowMaskBytes; ++bk) {
            uint32_t wi = bk >> 2;
            uint32_t ww = mw.w[(wi < 7u) ? wi : 7u];
            m8[pos++] = static_cast<uint8_t>((ww >> ((bk & 3u) << 3)) & 0xFFu);
        }
    }
}

static __attribute__((noinline)) __aicore__ void BuildStridedMaskUb(
    uint32_t ubMask, uint32_t maxRows, uint32_t D2, uint32_t S2, uint32_t szU, uint32_t tzU)
{
    uint32_t rowMaskBytes = D2 >> 3;
    uint32_t maskReps = (Align32(maxRows * rowMaskBytes) + 255u) >> 8;
    maskReps = (maskReps == 0u) ? 1u : maskReps;
    StridedMaskWords mw;
    CollectStridedMaskWords(mw, S2, szU, tzU);

    set_mask_norm();
    if (rowMaskBytes == 12u) {
        FillMaskPattern12B(ubMask, maskReps, mw.w[0], mw.w[1], mw.w[2]);
        return;
    }
    if (rowMaskBytes == 8u) {
        FillMaskPattern8B(ubMask, maskReps, mw.w[0], mw.w[1]);
        return;
    }
    if (rowMaskBytes == 16u) {
        FillMaskPattern16B(ubMask, maskReps, mw.w[0], mw.w[1], mw.w[2], mw.w[3]);
        return;
    }
    if (rowMaskBytes == 4u || rowMaskBytes == 2u || rowMaskBytes == 1u) {
        FillMaskPatternSmallB(ubMask, maskReps, rowMaskBytes, mw.w[0]);
        return;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    BuildStridedMaskScalar8(ubMask, maxRows, rowMaskBytes, mw);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void BuildUnalignedMaskGeneral(
    uint32_t ubMask, uint32_t totalMaskBytes, uint32_t maxRowsSlot,
    uint32_t rowMaskBytes, uint32_t S2, uint32_t elemBytes)
{
    FillUbPadExact(ubMask, totalMaskBytes, 0xFFFFFFFFu);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (elemBytes == 4u) {
        __ubuf__ uint8_t* m8 = reinterpret_cast<__ubuf__ uint8_t*>(ubMask);
        uint8_t tailM = static_cast<uint8_t>((1u << (S2 & 7u)) - 1u);
        uint32_t pos = rowMaskBytes - 1u;
        for (uint32_t r = 0u; r < maxRowsSlot; ++r) {
            m8[pos] = tailM;
            pos += rowMaskBytes;
        }
    } else {
        __ubuf__ uint16_t* m16 = reinterpret_cast<__ubuf__ uint16_t*>(ubMask);
        uint16_t tailM = static_cast<uint16_t>((1u << (S2 & 15u)) - 1u);
        uint32_t rowMaskH = rowMaskBytes >> 1;
        uint32_t pos = rowMaskH - 1u;
        for (uint32_t r = 0u; r < maxRowsSlot; ++r) {
            m16[pos] = tailM;
            pos += rowMaskH;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void BuildUnalignedMaskUb(
    uint32_t ubMask, uint32_t maxRowsSlot, uint32_t rowMaskBytes, uint32_t S2, uint32_t elemBytes)
{
    uint32_t totalMaskBytes = Align32(maxRowsSlot * rowMaskBytes);
    uint32_t maskReps = (totalMaskBytes + 255u) >> 8;
    maskReps = (maskReps == 0u) ? 1u : maskReps;
    set_mask_norm();
    if (rowMaskBytes == 1u || rowMaskBytes == 2u || rowMaskBytes == 4u) {
        uint32_t lim = rowMaskBytes << 3;
        uint32_t mv = (S2 >= lim) ? ((lim == 32u) ? 0xFFFFFFFFu : ((1u << lim) - 1u)) : ((1u << S2) - 1u);
        FillMaskPatternSmallB(ubMask, maskReps, rowMaskBytes, mv);
        return;
    }
    if (rowMaskBytes == 8u) {
        uint32_t wLo = (S2 >= 32u) ? 0xFFFFFFFFu : ((1u << S2) - 1u);
        uint32_t wHi = (S2 <= 32u) ? 0u : ((S2 >= 64u) ? 0xFFFFFFFFu : ((1u << (S2 - 32u)) - 1u));
        FillMaskPattern8B<true, true>(ubMask, maskReps, wLo, wHi);
        return;
    }
    BuildUnalignedMaskGeneral(ubMask, totalMaskBytes, maxRowsSlot, rowMaskBytes, S2, elemBytes);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
