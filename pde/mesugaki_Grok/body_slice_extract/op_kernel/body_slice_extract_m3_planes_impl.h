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

#include "body_slice_extract_vor_cold.h"
#include "body_slice_extract_strided_cold.h"
#include "body_slice_extract_pad_cold.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void Load2DPlanesFastB1Wave(
    __gm__ const uint8_t* xGm, uint32_t ubBase, uint32_t take,
    uint16_t s1U16, uint16_t lenBlk, uint16_t gapBlk,
    uint32_t planeOutB, int64_t xStrideB, int64_t& curOff)
{
    uint32_t u = ubBase;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < take; ++k) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(u),
                        const_cast<__gm__ uint8_t*>(xGm + curOff), 0, s1U16, lenBlk, gapBlk, 0);
        u += planeOutB;
        curOff += xStrideB;
    }
}

template <uint32_t Slot, uint32_t UbBuf>
static __aicore__ __attribute__((always_inline)) inline void Store2DPlanesFastB1Wave(
    __gm__ uint8_t*& dstPtr, uint32_t take, uint32_t planeOutB, bool hasNext)
{
    BODY_WAIT_FLAG_SLOT(PIPE_MTE2, PIPE_MTE3, Slot);
    uint32_t bytes = take * planeOutB;
    copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(UbBuf),
                    0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    dstPtr += bytes;
    if (hasNext) {
        BODY_SET_FLAG_SLOT(PIPE_MTE3, PIPE_MTE2, Slot);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Run2DPlanesFastB1Swp(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstPtr,
    int64_t curOff, int64_t xStrideB, uint32_t pCnt, uint32_t effSlot,
    uint16_t s1U16, uint16_t lenBlk, uint16_t gapBlk, uint32_t planeOutB)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 86016u;
    uint32_t remP = pCnt;
    uint32_t take0 = (remP < effSlot) ? remP : effSlot;
    remP -= take0;
    Load2DPlanesFastB1Wave(xGm, UB_S0, take0, s1U16, lenBlk, gapBlk, planeOutB, xStrideB, curOff);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    uint32_t iter = 0u;
#pragma clang loop unroll(disable)
    while (true) {
        uint32_t take1 = (remP < effSlot) ? remP : effSlot;
        if (take1 > 0u) {
            if (iter > 0u) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
            Load2DPlanesFastB1Wave(xGm, UB_S1, take1, s1U16, lenBlk, gapBlk, planeOutB, xStrideB, curOff);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            remP -= take1;
        }
        bool hasNextA = (remP > 0u);
        Store2DPlanesFastB1Wave<0u, UB_S0>(dstPtr, take0, planeOutB, hasNextA);
        if (take1 == 0u) {
            break;
        }
        uint32_t nextTake0 = (remP < effSlot) ? remP : effSlot;
        if (hasNextA) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            Load2DPlanesFastB1Wave(xGm, UB_S0, nextTake0, s1U16, lenBlk, gapBlk, planeOutB, xStrideB, curOff);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            remP -= nextTake0;
        }
        bool hasNextB = (remP > 0u);
        Store2DPlanesFastB1Wave<1u, UB_S1>(dstPtr, take1, planeOutB, hasNextB);
        if (!hasNextA) {
            break;
        }
        take0 = nextTake0;
        ++iter;
    }
}

static __aicore__ __attribute__((always_inline)) inline bool TryRun2DPlanesFastB1(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t effSlot, uint32_t x0)
{
    int32_t txi = stepUb[0u], tyi = stepUb[1u];
    if (!__builtin_expect(stepUb[2u] == 1 && (s.s1 == 1u || tyi > 0), 1)) {
        return false;
    }
    uint32_t rowBytes = s.s2 * elemBytes;
    uint64_t gb64 = (s.s1 == 1u) ? 0ULL : (static_cast<uint64_t>(d.d2) * static_cast<uint64_t>(tyi) - s.s2) * elemBytes;
    int32_t sxi = CropStartFast(stUb[0u], txi, d.d0);
    int32_t syi = CropStartFast(stUb[1u], tyi, d.d1);
    int32_t szi = CropStartFast(stUb[2u], 1, d.d2);
    int64_t xStrideB = static_cast<int64_t>(txi) * d.d1 * d.d2 * elemBytes;
    int64_t curOff = static_cast<int64_t>(SrcElemOff4(d.d0, d.d1, d.d2, 0u, sxi + static_cast<int32_t>(x0) * txi, syi, szi) * elemBytes);
    if (!__builtin_expect((((static_cast<uint64_t>(curOff) | static_cast<uint64_t>(xStrideB) | gb64) & 31ULL) == 0ULL) &&
                          ((gb64 >> 5) <= 65535ULL), 1)) {
        return false;
    }
    uint32_t planeOutB = s.s1 * rowBytes;
    Run2DPlanesFastB1Swp(xGm, yGm + static_cast<uint64_t>(pStart) * planeOutB,
                         curOff, xStrideB, pCnt, effSlot, static_cast<uint16_t>(s.s1),
                         static_cast<uint16_t>(rowBytes >> 5), static_cast<uint16_t>(gb64 >> 5), planeOutB);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void MainM32DPlanesImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    WorkSlice32 ws = SplitWork16(work, static_cast<uint32_t>(AscendC::GetBlockIdx()));
    uint32_t effSlot = static_cast<uint32_t>(work >> 32);
    if (ws.cnt == 0u) {
        return;
    }
    PackedSliceBF s = UnpackS012BF(s012bf);
    constexpr uint32_t UB_ST = 192000u, UB_STEP = 192512u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t b = 0u, bLast = 0u, x0 = 0u;
    ResolvePlaneBatchRange(s.b, s.s0, ws.start, ws.cnt, b, bLast, x0);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    bool allFast2D = (((reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint32_t elemBytes = 1u << (2u - ((s.flags >> 1) & 1u));
    PackedDims d = UnpackD012(d012);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(ApplyOutCacheHint(y, s.flags));
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);

    if (__builtin_expect(s.b == 1u && allFast2D, 1) &&
        TryRun2DPlanesFastB1(xGm, yGm, stUb, stepUb, d, s, elemBytes, ws.start, ws.cnt, effSlot, x0)) {
        return;
    }
    Run2DPlanesMultiCold(xGm, stUb, stepUb, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes,
                         ws.start, ws.cnt, effSlot, b, bLast, x0);
}

struct PadVorBatchSummary {
    bool allInBounds;
    bool allOob;
    bool allZ1Ty1;
    bool allMis0;
};

static __aicore__ __attribute__((always_inline)) inline bool IsPadBatchInBounds3D(
    const PackedSliceBF& s, const Axis32& ax, const Axis32& ay, const Axis32& az)
{
    return (ax.lo == 0 && ax.hi == static_cast<int32_t>(s.s0) &&
            ay.lo == 0 && ay.hi == static_cast<int32_t>(s.s1) &&
            az.lo == 0 && az.hi == static_cast<int32_t>(s.s2));
}

static __aicore__ __attribute__((always_inline)) inline bool IsPadBatchSliceOob(
    const Axis32& ax, const Axis32& ay, const Axis32& az, uint32_t curX, uint32_t takeB)
{
    return (ay.hi <= ay.lo) || (az.hi <= az.lo) || (ax.hi <= ax.lo) ||
           (static_cast<int32_t>(curX + takeB) <= ax.lo) || (static_cast<int32_t>(curX) >= ax.hi);
}

static __aicore__ __attribute__((always_inline)) inline void AnalyzePadVorBatches(
    PadVorBatchSummary& sum, const VorPlaneMetaCtx& m)
{
    sum.allInBounds = true;
    sum.allOob = true;
    sum.allZ1Ty1 = true;
    sum.allMis0 = true;
    uint32_t curX = m.x0, remCheck = m.ws.cnt;
#pragma clang loop unroll(disable)
    for (uint32_t bi = m.b; bi <= m.bLast; ++bi) {
        uint32_t takeB = (m.s.s0 - curX < remCheck) ? (m.s.s0 - curX) : remCheck;
        uint32_t jb = bi * 3u;
        int32_t t0 = m.stepUb[jb + 0u], t1 = m.stepUb[jb + 1u], t2 = m.stepUb[jb + 2u];
        Axis32 ax = ComputeAxisLeaf32(m.stUb[jb + 0u], static_cast<int32_t>(m.s.s0), t0, m.d.d0, false);
        Axis32 ay = ComputeAxisLeaf32(m.stUb[jb + 1u], static_cast<int32_t>(m.s.s1), t1, m.d.d1, false);
        Axis32 az = ComputeAxisLeaf32(m.stUb[jb + 2u], static_cast<int32_t>(m.s.s2), t2, m.d.d2, false);
        bool bIn = IsPadBatchInBounds3D(m.s, ax, ay, az);
        sum.allInBounds = sum.allInBounds && bIn;
        sum.allOob = sum.allOob && IsPadBatchSliceOob(ax, ay, az, curX, takeB);
        if (t1 != 1 || t2 != 1) {
            sum.allZ1Ty1 = false;
        } else if (bIn && (static_cast<uint32_t>(az.start) & m.alignMask) != 0u) {
            sum.allMis0 = false;
        }
        curX = 0u;
        remCheck -= takeB;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunPadVorAllOob(
    __gm__ uint8_t* yGm, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t padWord)
{
    uint64_t planeOutB = static_cast<uint64_t>(S1) * S2 * elemBytes;
    uint64_t totalOutB = static_cast<uint64_t>(pCnt) * planeOutB;
    uint32_t fillBytes = (totalOutB < 65536ULL) ? static_cast<uint32_t>(totalOutB) : 65536u;
    FillUbPadExact(0u, fillBytes, padWord);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    uint64_t dOff = static_cast<uint64_t>(pStart) * planeOutB;
    uint64_t remB = totalOutB;
#pragma clang loop unroll(disable)
    while (remB > 0ULL) {
        uint32_t cur = (remB < fillBytes) ? static_cast<uint32_t>(remB) : fillBytes;
        copy_ubuf_to_gm(yGm + dOff, reinterpret_cast<__ubuf__ uint8_t*>(0u),
                        0, 1, static_cast<uint16_t>(cur >> 5), 0, 0);
        dOff += cur;
        remB -= cur;
    }
}

static __aicore__ __attribute__((always_inline)) inline void MainPadVorImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint32_t padWord)
{
    VorPlaneMetaCtx m;
    if (!PrepareVorPlaneMeta(m, x, starts, steps, y, d012, s012bf, work)) {
        return;
    }
    PadVorBatchSummary sum;
    AnalyzePadVorBatches(sum, m);
    if (__builtin_expect(sum.allInBounds, 1)) {
        if (sum.allZ1Ty1 && sum.allMis0) {
            RunVorPlanesGeneralCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                                    m.elemBytes, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0, static_cast<uint32_t>((work >> 32) & 0xFFFFu));
            return;
        }
        if (sum.allZ1Ty1 && m.d.d2 <= 256u) {
            RunVorPlanesShiftedCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                                    m.elemBytes, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0, static_cast<uint32_t>(work >> 48));
            return;
        }
        RunVorPlanesStridedCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                                m.elemBytes, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0);
        return;
    }
    if (sum.allOob) {
        RunPadVorAllOob(m.yGm, m.s.s1, m.s.s2, m.elemBytes, m.ws.start, m.ws.cnt, padWord);
        return;
    }
    RunPadPartialPlanesCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                            m.elemBytes, padWord, m.ws.start, m.ws.cnt, m.b, m.x0);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
