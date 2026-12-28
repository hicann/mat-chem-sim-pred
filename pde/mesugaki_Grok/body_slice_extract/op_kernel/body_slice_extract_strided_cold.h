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

#include "body_slice_extract_cold_crop.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline bool CheckBatchesAllZ1PosY(
    __ubuf__ const int32_t* stepUb, uint32_t b, uint32_t bLast,
    uint32_t D2, uint32_t S1, uint32_t S2, uint32_t elemBytes)
{
#pragma clang loop unroll(disable)
    for (uint32_t bi = b; bi <= bLast; ++bi) {
        uint32_t j = bi * 3u;
        int32_t tyi = stepUb[j + 1u];
        if (stepUb[j + 2u] != 1) {
            return false;
        }
        if (S1 > 1u && (tyi <= 0 || (static_cast<uint64_t>(D2) * static_cast<uint64_t>(tyi) - S2) * elemBytes > 0xFFFFFFFFULL)) {
            return false;
        }
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void RunVorStridedZ1Batch(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t takeB, uint16_t s1U16, uint16_t lenBlk, uint16_t outBlk,
    uint32_t rowBytes, uint32_t planeOutB, uint32_t elemBytes,
    int64_t curOff, int64_t xStrideB, uint32_t gapB, bool fast2D,
    uint32_t& pCur, uint32_t& slot)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 65536u;
    uint16_t gapBlk = static_cast<uint16_t>(gapB >> 5);
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < takeB; ++k) {
        uint32_t ubBase = (slot == 0u) ? UB_S0 : UB_S1;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        if (fast2D) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubBase),
                            const_cast<__gm__ uint8_t*>(xGm + curOff), 0, s1U16, lenBlk, gapBlk, 0);
        } else {
            CopyGmToUbAlign2D(ubBase, xGm + curOff, s1U16, rowBytes, gapB, elemBytes);
        }
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        copy_ubuf_to_gm(yGm + static_cast<uint64_t>(pCur) * planeOutB,
                        reinterpret_cast<__ubuf__ uint8_t*>(ubBase), 0, 1, outBlk, 0, 0);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        curOff += xStrideB;
        ++pCur;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunVorStridedZ1PosY(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t b, uint32_t x0)
{
    uint32_t rowBytes = S2 * elemBytes;
    uint32_t planeOutB = S1 * rowBytes;
    uint16_t s1U16 = static_cast<uint16_t>(S1);
    uint16_t lenBlk = static_cast<uint16_t>(rowBytes >> 5);
    uint16_t outBlk = static_cast<uint16_t>(planeOutB >> 5);
    InitMte23Flags();
    uint32_t slot = 0u, pCur = pStart, pEnd = pStart + pCnt, cb = b, cx = x0;
#pragma clang loop unroll(disable)
    while (pCur < pEnd) {
        uint32_t jb = cb * 3u;
        int32_t txi = stepUb[jb + 0u], tyi = stepUb[jb + 1u];
        int32_t sxi = CropStartFast(stUb[jb + 0u], txi, D0);
        int32_t syi = CropStartFast(stUb[jb + 1u], tyi, D1);
        int32_t szi = CropStartFast(stUb[jb + 2u], 1, D2);
        int64_t xStrideB = static_cast<int64_t>(txi) * D1 * D2 * elemBytes;
        int64_t curOff = static_cast<int64_t>(SrcElemOff4(D0, D1, D2, cb, sxi + static_cast<int32_t>(cx) * txi, syi, szi) * elemBytes);
        uint32_t gapB = (S1 == 1u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(D2) * static_cast<uint64_t>(tyi) - S2) * elemBytes);
        bool fast2D = (((static_cast<uint64_t>(curOff) | static_cast<uint64_t>(xStrideB) | static_cast<uint64_t>(gapB)) & 31ULL) == 0ULL) &&
                      ((gapB >> 5) <= 65535u);
        uint32_t remB = S0 - cx;
        uint32_t takeB = (pEnd - pCur < remB) ? (pEnd - pCur) : remB;
        RunVorStridedZ1Batch(xGm, yGm, takeB, s1U16, lenBlk, outBlk, rowBytes, planeOutB, elemBytes,
                             curOff, xStrideB, gapB, fast2D, pCur, slot);
        cx = 0u;
        ++cb;
    }
    DrainMte23Flags();
}

static __aicore__ __attribute__((always_inline)) inline bool CheckBatchesPosYz(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t b, uint32_t bLast, uint32_t D2, uint32_t S2, uint32_t srcRowBytes)
{
    if (D2 > 256u || (srcRowBytes & 31u) != 0u) {
        return false;
    }
#pragma clang loop unroll(disable)
    for (uint32_t bi = b; bi <= bLast; ++bi) {
        uint32_t j = bi * 3u;
        int32_t tyi = stepUb[j + 1u], tzi = stepUb[j + 2u];
        int32_t szi = CropStartFast(stUb[j + 2u], tzi, D2);
        if (tyi <= 0 || tzi <= 1 || szi < 0) {
            return false;
        }
        if (static_cast<int64_t>(szi) + static_cast<int64_t>(S2 - 1u) * static_cast<int64_t>(tzi) >= static_cast<int64_t>(D2) ||
            (((static_cast<uint64_t>(tyi) - 1ULL) * srcRowBytes) >> 5) > 65535ULL) {
            return false;
        }
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void RunVorStridedPosYzBatch(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t takeB, int32_t tyi, uint16_t s1U16, uint16_t srcRowBlk, uint16_t fullBlk,
    uint16_t yGapBlk, uint16_t outBlk, uint32_t planeOutB, uint64_t cntElems, uint32_t elemBytes,
    int64_t curOff, int64_t xStrideB, uint32_t& pCur, uint32_t& slot)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 55552u, UB_IN1 = 93952u, UB_OUT1 = 149504u, UB_MASK = 187904u;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < takeB; ++k) {
        uint32_t ubIn = (slot == 0u) ? UB_IN0 : UB_IN1;
        uint32_t ubOut = (slot == 0u) ? UB_OUT0 : UB_OUT1;
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
        if (tyi == 1) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                            const_cast<__gm__ uint8_t*>(xGm + curOff), 0, 1, fullBlk, 0, 0);
        } else {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                            const_cast<__gm__ uint8_t*>(xGm + curOff), 0, s1U16, srcRowBlk, yGapBlk, 0);
        }
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, slot);
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
        RunVreduceV2Count<false>(ubOut, ubIn, UB_MASK, cntElems, elemBytes);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
        copy_ubuf_to_gm(yGm + static_cast<uint64_t>(pCur) * planeOutB,
                        reinterpret_cast<__ubuf__ uint8_t*>(ubOut), 0, 1, outBlk, 0, 0);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
        slot ^= 1u;
        curOff += xStrideB;
        ++pCur;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunVorStridedPosYz(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t b, uint32_t x0)
{
    constexpr uint32_t UB_MASK = 187904u;
    uint32_t srcRowBytes = D2 * elemBytes, planeInFull = S1 * srcRowBytes, planeOutB = S1 * S2 * elemBytes;
    uint16_t srcRowBlk = static_cast<uint16_t>(srcRowBytes >> 5);
    uint16_t fullBlk = static_cast<uint16_t>(planeInFull >> 5);
    uint16_t outBlk = static_cast<uint16_t>(planeOutB >> 5);
    uint16_t s1U16 = static_cast<uint16_t>(S1);
    uint64_t cntElems = static_cast<uint64_t>(S1) * D2;

    InitV23Flags();
    uint32_t slot = 0u, pCur = pStart, pEnd = pStart + pCnt, cb = b, cx = x0;
    uint32_t prevSz = 0xFFFFFFFFu, prevTz = 0u;
#pragma clang loop unroll(disable)
    while (pCur < pEnd) {
        uint32_t jb = cb * 3u;
        int32_t txi = stepUb[jb + 0u], tyi = stepUb[jb + 1u], tzi = stepUb[jb + 2u];
        int32_t sxi = CropStartFast(stUb[jb + 0u], txi, D0);
        int32_t syi = CropStartFast(stUb[jb + 1u], tyi, D1);
        int32_t szi = CropStartFast(stUb[jb + 2u], tzi, D2);
        uint32_t szU = static_cast<uint32_t>(szi), tzU = static_cast<uint32_t>(tzi);
        if (szU != prevSz || tzU != prevTz) {
            pipe_barrier(PIPE_V);
            BuildStridedMaskUb(UB_MASK, S1, D2, S2, szU, tzU);
            prevSz = szU;
            prevTz = tzU;
        }
        int64_t xStrideB = static_cast<int64_t>(txi) * D1 * D2 * elemBytes;
        int64_t curOff = static_cast<int64_t>(SrcElemOff4(D0, D1, D2, cb, sxi + static_cast<int32_t>(cx) * txi, syi, 0) * elemBytes);
        uint16_t yGapBlk = static_cast<uint16_t>(((static_cast<uint32_t>(tyi) - 1u) * srcRowBytes) >> 5);
        uint32_t remB = S0 - cx;
        uint32_t takeB = (pEnd - pCur < remB) ? (pEnd - pCur) : remB;
        RunVorStridedPosYzBatch(xGm, yGm, takeB, tyi, s1U16, srcRowBlk, fullBlk, yGapBlk, outBlk,
                                planeOutB, cntElems, elemBytes, curOff, xStrideB, pCur, slot);
        cx = 0u;
        ++cb;
    }
    DrainV23Flags();
    set_vector_mask(~0ULL, ~0ULL);
}

static __attribute__((noinline)) __aicore__ void RunVorPlanesStridedCold(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t b, uint32_t bLast, uint32_t x0)
{
    if (CheckBatchesAllZ1PosY(stepUb, b, bLast, D2, S1, S2, elemBytes)) {
        RunVorStridedZ1PosY(xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, S2, elemBytes, pStart, pCnt, b, x0);
        return;
    }
    if (CheckBatchesPosYz(stUb, stepUb, b, bLast, D2, S2, D2 * elemBytes)) {
        RunVorStridedPosYz(xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, S2, elemBytes, pStart, pCnt, b, x0);
        return;
    }
    RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, S2, elemBytes,
                          static_cast<uint64_t>(pStart) * S1, static_cast<uint64_t>(pCnt) * S1, b, x0, 0u);
}

template <bool WithYStride>
static __aicore__ __attribute__((always_inline)) inline bool InitBatches2DTable(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __ubuf__ int64_t* bBaseUb, __ubuf__ int64_t* bStrideUb,
    __ubuf__ int64_t* bYStrUb, __ubuf__ uint32_t* bGapUb,
    uint32_t b, uint32_t bLast, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S1, uint32_t S2, uint32_t elemBytes, bool& allFast2D)
{
#pragma clang loop unroll(disable)
    for (uint32_t bi = b; bi <= bLast; ++bi) {
        uint32_t jb = bi * 3u;
        int32_t txi = stepUb[jb + 0u], tyi = stepUb[jb + 1u];
        if (stepUb[jb + 2u] != 1) {
            return false;
        }
        if (S1 > 1u && (tyi <= 0 || (static_cast<uint64_t>(D2) * static_cast<uint64_t>(tyi) - S2) * elemBytes > 0xFFFFFFFFULL)) {
            return false;
        }
        int32_t sxi = CropStartFast(stUb[jb + 0u], txi, D0);
        int32_t syi = CropStartFast(stUb[jb + 1u], tyi, D1);
        int32_t szi = CropStartFast(stUb[jb + 2u], 1, D2);
        int64_t bb = static_cast<int64_t>(SrcElemOff4(D0, D1, D2, bi, sxi, syi, szi) * elemBytes);
        int64_t bs = static_cast<int64_t>(txi) * D1 * D2 * elemBytes;
        int64_t by = static_cast<int64_t>(tyi) * D2 * elemBytes;
        uint32_t gb = (S1 == 1u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(D2) * static_cast<uint64_t>(tyi) - S2) * elemBytes);
        bBaseUb[bi] = bb;
        bStrideUb[bi] = bs;
        if constexpr (WithYStride) {
            bYStrUb[bi] = by;
        }
        bGapUb[bi] = gb;
        uint64_t alignBits = static_cast<uint64_t>(bb) | static_cast<uint64_t>(bs) | static_cast<uint64_t>(gb);
        if constexpr (WithYStride) {
            alignBits |= static_cast<uint64_t>(by);
        }
        if ((alignBits & 31ULL) != 0ULL || (gb >> 5) > 65535u) {
            allFast2D = false;
        }
    }
    return true;
}

template <bool Fast2D>
static __aicore__ __attribute__((always_inline)) inline void Load2DPlanesMultiSlot(
    __gm__ const uint8_t* xGm, __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    __ubuf__ const uint32_t* bGapUb, uint32_t ubBase, uint32_t take,
    uint32_t S0, uint16_t s1U16, uint16_t lenBlk, uint32_t rowBytes, uint32_t planeOutB, uint32_t elemBytes,
    uint32_t bLast, uint32_t& b, uint32_t& x0, int64_t& curOff, int64_t& xStrideB, uint32_t& srcGapB)
{
    uint32_t u = ubBase;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < take; ++k) {
        if constexpr (Fast2D) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(u),
                            const_cast<__gm__ uint8_t*>(xGm + curOff), 0, s1U16, lenBlk,
                            static_cast<uint16_t>(srcGapB >> 5), 0);
        } else {
            CopyGmToUbAlign2D(u, xGm + curOff, s1U16, rowBytes, srcGapB, elemBytes);
        }
        u += planeOutB;
        ++x0;
        if (__builtin_expect(x0 == S0, 0)) {
            x0 = 0u;
            ++b;
            if (b <= bLast) {
                curOff = bBaseUb[b];
                xStrideB = bStrideUb[b];
                srcGapB = bGapUb[b];
            }
        } else {
            curOff += xStrideB;
        }
    }
}

template <bool Fast2D>
static __aicore__ __attribute__((always_inline)) inline void Run2DPlanesMultiLoop(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb, __ubuf__ const uint32_t* bGapUb,
    uint32_t S0, uint16_t s1U16, uint16_t lenBlk, uint32_t rowBytes, uint32_t planeOutB, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t effSlot, uint32_t b, uint32_t bLast, uint32_t x0)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 86016u;
    int64_t xStrideB = bStrideUb[b];
    int64_t curOff = bBaseUb[b] + static_cast<int64_t>(x0) * xStrideB;
    uint32_t srcGapB = bGapUb[b];
    uint32_t pCur = pStart, pEnd = pStart + pCnt, slot = 0u;
    InitMte23Flags();
#pragma clang loop unroll(disable)
    while (pCur < pEnd) {
        uint32_t take = (pEnd - pCur < effSlot) ? (pEnd - pCur) : effSlot;
        uint32_t ubBase = (slot == 0u) ? UB_S0 : UB_S1;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        Load2DPlanesMultiSlot<Fast2D>(xGm, bBaseUb, bStrideUb, bGapUb, ubBase, take, S0, s1U16, lenBlk,
                                      rowBytes, planeOutB, elemBytes, bLast, b, x0, curOff, xStrideB, srcGapB);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        if constexpr (Fast2D) {
            copy_ubuf_to_gm(yGm + static_cast<uint64_t>(pCur) * planeOutB,
                            reinterpret_cast<__ubuf__ uint8_t*>(ubBase),
                            0, 1, static_cast<uint16_t>((take * planeOutB) >> 5), 0, 0);
        } else {
            CopyUbToGm1D(yGm + static_cast<uint64_t>(pCur) * planeOutB, ubBase, take * planeOutB, elemBytes);
        }
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        pCur += take;
    }
    DrainMte23Flags();
}

static __attribute__((noinline)) __aicore__ void Run2DPlanesMultiCold(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t effSlot, uint32_t b, uint32_t bLast, uint32_t x0)
{
    uint32_t rowBytes = S2 * elemBytes;
    uint32_t planeOutB = S1 * rowBytes;
    uint16_t lenBlk = static_cast<uint16_t>(rowBytes >> 5);
    uint16_t s1U16 = static_cast<uint16_t>(S1);
    bool allFast2D = (((reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL);

    constexpr uint32_t UB_BBASE = 193024u, UB_BSTRIDE = 193088u, UB_BGAP = 193152u;
    __ubuf__ int64_t* bBaseUb = reinterpret_cast<__ubuf__ int64_t*>(UB_BBASE);
    __ubuf__ int64_t* bStrideUb = reinterpret_cast<__ubuf__ int64_t*>(UB_BSTRIDE);
    __ubuf__ uint32_t* bGapUb = reinterpret_cast<__ubuf__ uint32_t*>(UB_BGAP);

    if (!InitBatches2DTable<false>(stUb, stepUb, bBaseUb, bStrideUb, nullptr, bGapUb,
                                   b, bLast, D0, D1, D2, S1, S2, elemBytes, allFast2D)) {
        RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, S2, elemBytes,
                              static_cast<uint64_t>(pStart) * S1, static_cast<uint64_t>(pCnt) * S1, b, x0, 0u);
        return;
    }
    if (allFast2D) {
        Run2DPlanesMultiLoop<true>(xGm, yGm, bBaseUb, bStrideUb, bGapUb, S0, s1U16, lenBlk,
                                   rowBytes, planeOutB, elemBytes, pStart, pCnt, effSlot, b, bLast, x0);
    } else {
        Run2DPlanesMultiLoop<false>(xGm, yGm, bBaseUb, bStrideUb, bGapUb, S0, s1U16, lenBlk,
                                    rowBytes, planeOutB, elemBytes, pStart, pCnt, effSlot, b, bLast, x0);
    }
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
