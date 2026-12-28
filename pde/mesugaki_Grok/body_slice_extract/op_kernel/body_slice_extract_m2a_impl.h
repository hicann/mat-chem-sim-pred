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

static __aicore__ __attribute__((always_inline)) inline bool CheckAllBatchesM2a(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t B, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1)
{
#pragma clang loop unroll(disable)
    for (uint32_t bi = 0u; bi < B; ++bi) {
        uint32_t j = bi * 3u;
        int32_t tx = stepUb[j + 0u], ty = stepUb[j + 1u], tz = stepUb[j + 2u];
        int32_t sy = CropStartFast(stUb[j + 1u], ty, D1);
        int32_t sz = CropStartFast(stUb[j + 2u], tz, D2);
        if (tz != 1 || sz != 0 || (S1 > 1u && ty != 1) || (S0 > 1u && (sy != 0 || tx != 1))) {
            return false;
        }
    }
    return true;
}

static __attribute__((noinline)) __aicore__ void RunM2aMultiBatchCold(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    GM_ADDR y, uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t flags, uint32_t elemBytes,
    uint32_t id, uint32_t cores, uint32_t b, uint64_t offInB,
    uint64_t gStart, uint64_t gEnd, uint64_t batchBytes, uint32_t slotBytes, bool aligned32)
{
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(ApplyOutCacheHint(y, flags));
    if (!CheckAllBatchesM2a(stUb, stepUb, B, D1, D2, S0, S1)) {
        RunCropStridedColdUb(xGm, stUb, stepUb, yGm, B, D0, D1, D2, S0, S1, S2, elemBytes, id, cores);
        return;
    }
    InitMte23Flags();
    uint32_t slot = 0u;
    uint64_t cur = gStart;
#pragma clang loop unroll(disable)
    while (cur < gEnd) {
        uint64_t availB = batchBytes - offInB;
        uint64_t take = (gEnd - cur < availB) ? (gEnd - cur) : availB;
        uint32_t j = b * 3u;
        int32_t sx = CropStartFast(stUb[j + 0u], stepUb[j + 0u], D0);
        int32_t sy = CropStartFast(stUb[j + 1u], stepUb[j + 1u], D1);
        uint64_t sBaseB = SrcElemOff4(D0, D1, D2, b, sx, sy, 0) * elemBytes + offInB;
        if (aligned32 && ((sBaseB | cur | take) & 31ULL) == 0ULL) {
            CopyRangePingPongAligned(yGm + cur, xGm + sBaseB, take, slotBytes, slot);
        } else {
            CopyRangePingPong(yGm + cur, xGm + sBaseB, take, elemBytes, slotBytes, slot);
        }
        cur += take;
        ++b;
        offInB = 0ULL;
    }
    DrainMte23Flags();
}

static __aicore__ __attribute__((always_inline)) inline void M2aFullTwoWaveCopy(
    __gm__ const uint8_t* xMy, __gm__ uint8_t* yMy, uint32_t curL, uint64_t rem)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 92160u;
    if (rem == 0ULL) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(yMy, reinterpret_cast<__ubuf__ uint8_t*>(UB_S0), 0, 1, static_cast<uint16_t>(curL >> 5), 0, 0);
        return;
    }
    uint16_t b0 = static_cast<uint16_t>(curL >> 5), b1 = static_cast<uint16_t>(rem >> 5);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UB_S1), const_cast<__gm__ uint8_t*>(xMy + curL), 0, 1, b1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(yMy, reinterpret_cast<__ubuf__ uint8_t*>(UB_S0), 0, 1, b0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(yMy + curL, reinterpret_cast<__ubuf__ uint8_t*>(UB_S1), 0, 1, b1, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void M2aFullIdentityCopy(
    __gm__ const uint8_t* xMy, __gm__ uint8_t* yMy,
    uint64_t myLen, uint32_t curL, uint32_t slotBytes)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 92160u;
    uint64_t rem = myLen - curL;
    if (__builtin_expect(rem <= 90112ULL, 1)) {
        M2aFullTwoWaveCopy(xMy, yMy, curL, rem);
        return;
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    uint32_t slot = 0u;
    uint64_t pos = 0ULL;
#pragma clang loop unroll(disable)
    while (true) {
        uint64_t nxtPos = pos + curL;
        uint32_t nxtL = 0u, nxtSlot = slot ^ 1u;
        if (nxtPos < myLen) {
            uint64_t r = myLen - nxtPos;
            nxtL = (r < slotBytes) ? static_cast<uint32_t>(r) : slotBytes;
            BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, nxtSlot);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>((nxtSlot == 0u) ? UB_S0 : UB_S1),
                            const_cast<__gm__ uint8_t*>(xMy + nxtPos), 0, 1, static_cast<uint16_t>(nxtL >> 5), 0, 0);
            BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, nxtSlot);
        }
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        copy_ubuf_to_gm(yMy + pos, reinterpret_cast<__ubuf__ uint8_t*>((slot == 0u) ? UB_S0 : UB_S1),
                        0, 1, static_cast<uint16_t>(curL >> 5), 0, 0);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        if (nxtPos >= myLen) {
            break;
        }
        pos = nxtPos; curL = nxtL; slot = nxtSlot;
    }
    DrainMte23Flags();
}

static __aicore__ __attribute__((always_inline)) inline bool IsM2aFullIdentity(
    __ubuf__ const int32_t* st, __ubuf__ const int32_t* sp, const PackedDims& d)
{
    return (sp[0u] == 1 && sp[1u] == 1 && sp[2u] == 1) &&
           (st[0u] == 0 || st[0u] == -static_cast<int32_t>(d.d0)) &&
           (st[1u] == 0 || st[1u] == -static_cast<int32_t>(d.d1)) &&
           (st[2u] == 0 || st[2u] == -static_cast<int32_t>(d.d2));
}

static __aicore__ __attribute__((always_inline)) inline void MainM2aFullImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    PackedDims d = UnpackD012(d012);
    uint32_t flags = static_cast<uint32_t>(s012bf >> 56);
    constexpr uint32_t UB_S0 = 0u, UB_ST = 184320u, UB_STEP = 184576u;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_ST),
                    reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_STEP),
                    reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t id = static_cast<uint32_t>(AscendC::GetBlockIdx()), cores = static_cast<uint32_t>(AscendC::GetBlockNum());
    WorkSlice32 ws = SplitWork24(work, id);
    uint32_t slotBytes = static_cast<uint32_t>(work >> 36), elemBytes = (flags & 2u) ? 2u : 4u;
    uint64_t totalBytes = static_cast<uint64_t>(d.d0) * d.d1 * d.d2 * elemBytes;
    uint64_t gStart = static_cast<uint64_t>(ws.start) << 9, gEnd = static_cast<uint64_t>(ws.start + ws.cnt) << 9;
    gEnd = (gEnd > totalBytes) ? totalBytes : gEnd;

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    uint64_t myLen = (gStart < gEnd) ? (gEnd - gStart) : 0ULL;
    uint32_t curL = 0u;
    if (myLen > 0ULL) {
        curL = (myLen < slotBytes) ? static_cast<uint32_t>(myLen) : slotBytes;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UB_S0),
                        const_cast<__gm__ uint8_t*>(xGm + gStart), 0, 1, static_cast<uint16_t>(curL >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* st = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* sp = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    if (__builtin_expect(IsM2aFullIdentity(st, sp, d), 1)) {
        if (myLen > 0ULL) {
            M2aFullIdentityCopy(xGm + gStart, reinterpret_cast<__gm__ uint8_t*>(ApplyOutCacheHint(y, flags)) + gStart, myLen, curL, slotBytes);
        }
        return;
    }
    if (myLen > 0ULL) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        pipe_barrier(PIPE_ALL);
    }
    RunCropStridedColdUb(xGm, st, sp, reinterpret_cast<__gm__ uint8_t*>(y),
                         1u, d.d0, d.d1, d.d2, d.d0, d.d1, d.d2, elemBytes, id, cores);
}

template <uint32_t Slot, uint32_t UbSlot>
static __aicore__ __attribute__((always_inline)) inline uint32_t M2aLoadSlotChunk(
    __gm__ const uint8_t* xMy, uint64_t& cur, uint64_t myLen, uint32_t slotBytes, bool waitPrev)
{
    uint64_t r = myLen - cur;
    uint32_t len = (r < slotBytes) ? static_cast<uint32_t>(r) : slotBytes;
    if (waitPrev) {
        BODY_WAIT_FLAG_SLOT(PIPE_MTE3, PIPE_MTE2, Slot);
    }
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UbSlot),
                    const_cast<__gm__ uint8_t*>(xMy + cur), 0, 1, static_cast<uint16_t>(len >> 5), 0, 0);
    BODY_SET_FLAG_SLOT(PIPE_MTE2, PIPE_MTE3, Slot);
    cur += len;
    return len;
}

template <uint32_t Slot, uint32_t UbSlot>
static __aicore__ __attribute__((always_inline)) inline void M2aStoreSlotChunk(
    __gm__ uint8_t* yMy, uint64_t pos, uint32_t len, bool hasNext)
{
    BODY_WAIT_FLAG_SLOT(PIPE_MTE2, PIPE_MTE3, Slot);
    copy_ubuf_to_gm(yMy + pos, reinterpret_cast<__ubuf__ uint8_t*>(UbSlot),
                    0, 1, static_cast<uint16_t>(len >> 5), 0, 0);
    if (hasNext) {
        BODY_SET_FLAG_SLOT(PIPE_MTE3, PIPE_MTE2, Slot);
    }
}

static __aicore__ __attribute__((always_inline)) inline void M2aSingleBatchSwpCopy(
    __gm__ const uint8_t* xMy, __gm__ uint8_t* yMy, uint64_t myLen, uint32_t slotBytes)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 92160u;
    uint64_t cur = 0ULL, posA = 0ULL;
    uint32_t len0 = M2aLoadSlotChunk<0u, UB_S0>(xMy, cur, myLen, slotBytes, false);
    uint32_t iter = 0u;
#pragma clang loop unroll(disable)
    while (true) {
        bool hasB = (cur < myLen);
        uint64_t posB = cur;
        uint32_t len1 = hasB ? M2aLoadSlotChunk<1u, UB_S1>(xMy, cur, myLen, slotBytes, iter > 0u) : 0u;
        bool hasNextA = (cur < myLen);
        M2aStoreSlotChunk<0u, UB_S0>(yMy, posA, len0, hasNextA);
        if (!hasB) {
            break;
        }
        uint64_t nextPosA = cur;
        uint32_t nextLen0 = hasNextA ? M2aLoadSlotChunk<0u, UB_S0>(xMy, cur, myLen, slotBytes, true) : 0u;
        bool hasNextB = (cur < myLen);
        M2aStoreSlotChunk<1u, UB_S1>(yMy, posB, len1, hasNextB);
        if (!hasNextA) {
            break;
        }
        posA = nextPosA;
        len0 = nextLen0;
        ++iter;
    }
}

static __aicore__ __attribute__((always_inline)) inline bool TryMainM2aSingleBatchFast(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    GM_ADDR y, const PackedDims& d, const PackedSliceBF& s, uint32_t b, uint32_t elemBytes,
    uint64_t offInB, uint64_t gStart, uint64_t myLen, uint32_t slotBytes)
{
    uint32_t j = b * 3u;
    int32_t tx = stepUb[j + 0u], ty = stepUb[j + 1u], tz = stepUb[j + 2u];
    int32_t sy = stUb[j + 1u];
    if (sy < 0) sy += static_cast<int32_t>(d.d1);
    int32_t sz = stUb[j + 2u];
    if (sz < 0) sz += static_cast<int32_t>(d.d2);
    bool okB = (tz == 1) && (sz == 0) && (s.s1 == 1u || ty == 1) && (s.s0 == 1u || (sy == 0 && tx == 1));
    if (!__builtin_expect(okB, 1)) {
        return false;
    }
    int32_t sx = stUb[j + 0u];
    if (sx < 0) sx += static_cast<int32_t>(d.d0);
    if (!__builtin_expect(static_cast<uint32_t>(sx) < d.d0, 1)) {
        return false;
    }
    uint64_t sBase = SrcElemOff4(d.d0, d.d1, d.d2, b, sx, sy, 0) * elemBytes + offInB;
    if (!__builtin_expect((sBase & 31ULL) == 0ULL, 1)) {
        return false;
    }
    __gm__ uint8_t* yMy = reinterpret_cast<__gm__ uint8_t*>(ApplyOutCacheHint(y, s.flags)) + gStart;
    M2aSingleBatchSwpCopy(xGm + sBase, yMy, myLen, slotBytes);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void MainM2aImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    PackedSliceBF s = UnpackS012BF(s012bf);
    constexpr uint32_t UB_ST = 184320u, UB_STEP = 184576u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t id = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t cores = static_cast<uint32_t>(AscendC::GetBlockNum());
    WorkSlice32 ws = SplitWork24(work, id);
    uint32_t slotBytes = static_cast<uint32_t>(work >> 36);
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u;

    uint64_t batchBytes = static_cast<uint64_t>(s.s0) * s.s1 * s.s2 * elemBytes;
    uint64_t totalBytes = static_cast<uint64_t>(s.b) * batchBytes;
    uint64_t gStart = static_cast<uint64_t>(ws.start) << 9;
    uint64_t gEnd = static_cast<uint64_t>(ws.start + ws.cnt) << 9;
    if (gEnd > totalBytes) gEnd = totalBytes;
    if (gStart >= gEnd) return;
    uint64_t myLen = gEnd - gStart;

    uint32_t b = 0u;
    uint64_t offInB = gStart;
    if (s.b > 1u) {
#pragma clang loop unroll(disable)
        while (offInB >= batchBytes) {
            offInB -= batchBytes;
            ++b;
        }
    }
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    bool singleBatch = (offInB + myLen <= batchBytes);
    bool aligned32 = ((reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(y) |
                       gStart | myLen | static_cast<uint64_t>(slotBytes)) & 31ULL) == 0ULL;

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    PackedDims d = UnpackD012(d012);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);

    if (__builtin_expect(singleBatch && aligned32, 1) &&
        TryMainM2aSingleBatchFast(xGm, stUb, stepUb, y, d, s, b, elemBytes, offInB, gStart, myLen, slotBytes)) {
        return;
    }
    RunM2aMultiBatchCold(xGm, stUb, stepUb, y, s.b, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, s.flags, elemBytes,
                         id, cores, b, offInB, gStart, gEnd, batchBytes, slotBytes, aligned32);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
