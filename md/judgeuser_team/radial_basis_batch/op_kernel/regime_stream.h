/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "rbf_common.h"

namespace NsRadialBasis {

struct StrCoeffs {
    float cs0, cs1, cs2, cs3;
    float cq0, cq1, cq2, cq3;
};

struct StrTilePlan {
    int64_t sStart;
    int64_t mySlots;
    int64_t numTiles;
    bool splitLast2;
    int64_t last2Off;
    int64_t last2Tot;
    int64_t splitA;
};

__aicore__ inline void GetStrTileBounds(
    const StrTilePlan& plan, int64_t tIdx, int64_t& baseOut, uint32_t& slotsOut)
{
    if (plan.splitLast2 && tIdx == plan.numTiles - 2) {
        baseOut = plan.sStart + plan.last2Off;
        slotsOut = static_cast<uint32_t>(plan.splitA);
    } else if (plan.splitLast2 && tIdx == plan.numTiles - 1) {
        baseOut = plan.sStart + plan.last2Off + plan.splitA;
        slotsOut = static_cast<uint32_t>(plan.last2Tot - plan.splitA);
    } else {
        const int64_t off = tIdx * static_cast<int64_t>(kStrTile);
        const int64_t rem = plan.mySlots - off;
        baseOut = plan.sStart + off;
        slotsOut = (rem < static_cast<int64_t>(kStrTile)) ? static_cast<uint32_t>(rem) : kStrTile;
    }
}

__aicore__ inline StrCoeffs InitStreamCoeffsAndVa(float invSpan, float cEnv5)
{
    const float invSp2 = invSpan * invSpan;
    const float invSp4 = invSp2 * invSp2;
    const float invSp6 = invSp4 * invSp2;
    const float invSp8 = invSp4 * invSp4;
    StrCoeffs c{
        cEnv5 * kCs3_0, cEnv5 * kCs3_1 * invSp2, cEnv5 * kCs3_2 * invSp4, cEnv5 * kCs3_3 * invSp6,
        kCq3_0 * invSp2, kCq3_1 * invSp4, kCq3_2 * invSp6, kCq3_3 * invSp8
    };
    auto* vaDst = reinterpret_cast<__ubuf__ uint64_t*>(kStrOffVaDst);
    auto* vaSrc = reinterpret_cast<__ubuf__ uint64_t*>(kStrOffVaSrc);
    WriteVaDst8(vaDst, kStrOffOut);
    WriteVaSrc8Ptrs(vaSrc, kStrOffP0, kStrOffP1, kStrOffP2, kStrOffP3,
                    kStrOffP4, kStrOffP5, kStrOffP6, kStrOffP7);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    vld_va_reg(VA0, vaDst, L128);
    vld_va_reg(VA1, vaDst, H128);
    vld_va_reg(VA2, vaSrc, L128);
    vld_va_reg(VA3, vaSrc, H128);
    return c;
}

__aicore__ inline void StreamP5FastLo(
    __ubuf__ float* curDPtr, __ubuf__ int32_t* curIdxPtr,
    StrCoeffs c, uint8_t reps, float r_c, float r_min, bool relMte2, event_t curEv)
{
    auto* e0 = reinterpret_cast<__ubuf__ float*>(kStrOffE0);
    auto* e2 = reinterpret_cast<__ubuf__ float*>(kStrOffE2);
    auto* e4 = reinterpret_cast<__ubuf__ float*>(kStrOffE4);
    auto* o1 = reinterpret_cast<__ubuf__ float*>(kStrOffO1);
    auto* o3b = reinterpret_cast<__ubuf__ float*>(kStrOffO3B);
    auto* o5 = reinterpret_cast<__ubuf__ float*>(kStrOffO5);
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(kStrOffO3);
    vmins(e0, curDPtr, r_c, reps, 1U, 1U, 8U, 8U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(e2), curIdxPtr, 31, reps, 1U, 1U, 8U, 8U, false);
    if (relMte2) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(curEv);
    }
    vmaxs(e4, e0, r_min, reps, 1U, 1U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(e2), reps, 1U, 1U, 8U, 8U);
    vadds(o1, e4, -r_c, reps, 1U, 1U, 8U, 8U);
    vadds(e0, e4, -r_min, reps, 1U, 1U, 8U, 8U);
    vmul(o3b, o1, o1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(o5, e0, e0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(e2, o3b, o3b, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(o3b, o5, c.cq3, reps, 1U, 1U, 8U, 8U);
    vmul(e0, e2, o1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(e4, o5, c.cs3, reps, 1U, 1U, 8U, 8U);
    vadds(e2, o3b, c.cq2, reps, 1U, 1U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(o1),
         reinterpret_cast<__ubuf__ uint16_t*>(e0), posMskPtr, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(e0, e4, c.cs2, reps, 1U, 1U, 8U, 8U);
}

__aicore__ inline void StreamP5FastHiExpand(uint8_t reps)
{
    auto *p0 = reinterpret_cast<__ubuf__ float*>(kStrOffP0), *p1 = reinterpret_cast<__ubuf__ float*>(kStrOffP1);
    auto *p2 = reinterpret_cast<__ubuf__ float*>(kStrOffP2), *p3 = reinterpret_cast<__ubuf__ float*>(kStrOffP3);
    auto *p4 = reinterpret_cast<__ubuf__ float*>(kStrOffP4), *p5 = reinterpret_cast<__ubuf__ float*>(kStrOffP5);
    auto *p6 = reinterpret_cast<__ubuf__ float*>(kStrOffP6), *p7 = reinterpret_cast<__ubuf__ float*>(kStrOffP7);
    auto *e0 = reinterpret_cast<__ubuf__ float*>(kStrOffE0), *e0b = reinterpret_cast<__ubuf__ float*>(kStrOffE0B);
    auto *e2 = reinterpret_cast<__ubuf__ float*>(kStrOffE2), *e4 = reinterpret_cast<__ubuf__ float*>(kStrOffE4);
    auto *o1 = reinterpret_cast<__ubuf__ float*>(kStrOffO1), *o1b = reinterpret_cast<__ubuf__ float*>(kStrOffO1B);
    auto *o3 = reinterpret_cast<__ubuf__ float*>(kStrOffO3), *o5 = reinterpret_cast<__ubuf__ float*>(kStrOffO5);
    vadds(o3, e2, 4.0f, reps, 1U, 1U, 8U, 8U);
    vadds(o5, e2, 2.0f, reps, 1U, 1U, 8U, 8U);
    vmul(e4, e2, o3, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(o1, o5, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(o5, e4, 3.0f, reps, 1U, 1U, 8U, 8U);
    vadds(p1, o1, 0.0f, reps, 1U, 1U, 8U, 8U);
    vadds(o3, e4, 4.0f, reps, 1U, 1U, 8U, 8U);
    vadds(e2, e4, 2.0f, reps, 1U, 1U, 8U, 8U);
    vmul(p2, o5, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(o5, e4, o3, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(e0, e2, o1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(o1b, o5, 2.0f, reps, 1U, 1U, 8U, 8U);
    vadds(p3, e0, 0.0f, reps, 1U, 1U, 8U, 8U);
    vadds(e4, o5, 2.0f, reps, 1U, 1U, 8U, 8U);
    vadds(e0b, o5, 3.0f, reps, 1U, 1U, 8U, 8U);
    vmul(o5, e4, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p7, o1b, e0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(e2, o1b, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(p6, o5, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p5, e0b, o1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(p4, e2, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void StreamP5FastHi(StrCoeffs c, uint8_t reps)
{
    auto* p0 = reinterpret_cast<__ubuf__ float*>(kStrOffP0);
    auto* e0 = reinterpret_cast<__ubuf__ float*>(kStrOffE0);
    auto* e2 = reinterpret_cast<__ubuf__ float*>(kStrOffE2);
    auto* e4 = reinterpret_cast<__ubuf__ float*>(kStrOffE4);
    auto* o1 = reinterpret_cast<__ubuf__ float*>(kStrOffO1);
    auto* o3 = reinterpret_cast<__ubuf__ float*>(kStrOffO3);
    auto* o5 = reinterpret_cast<__ubuf__ float*>(kStrOffO5);
    vmul(e4, e2, o5, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(e2, e0, o5, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(e0, e4, c.cq1, reps, 1U, 1U, 8U, 8U);
    vadds(e4, e2, c.cs1, reps, 1U, 1U, 8U, 8U);
    vmul(o3, e0, o5, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(e2, e4, o5, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(e0, o3, c.cq0, reps, 1U, 1U, 8U, 8U);
    vadds(e4, e2, c.cs0, reps, 1U, 1U, 8U, 8U);
    vmul(e2, o5, e0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p0, o1, e4, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    StreamP5FastHiExpand(reps);
}

__aicore__ inline void StreamComputeGeneral(
    __ubuf__ float* curDPtr, __ubuf__ int32_t* curIdxPtr,
    const AscendC::LocalTensor<float>& ubP4Tensor,
    uint8_t reps, int32_t pOrder, float r_c, float r_min, float negSpInvRc, float invSpan,
    bool relMte2, event_t curEv)
{
    auto* p0 = reinterpret_cast<__ubuf__ float*>(kStrOffP0);
    auto* p1 = reinterpret_cast<__ubuf__ float*>(kStrOffP1);
    auto* p2 = reinterpret_cast<__ubuf__ float*>(kStrOffP2);
    auto* p3 = reinterpret_cast<__ubuf__ float*>(kStrOffP3);
    auto* p4 = reinterpret_cast<__ubuf__ float*>(kStrOffP4);
    auto* p5 = reinterpret_cast<__ubuf__ float*>(kStrOffP5);
    auto* p6 = reinterpret_cast<__ubuf__ float*>(kStrOffP6);
    auto* p7 = reinterpret_cast<__ubuf__ float*>(kStrOffP7);
    auto* e0 = reinterpret_cast<__ubuf__ float*>(kStrOffE0);
    auto* o1 = reinterpret_cast<__ubuf__ float*>(kStrOffO1);
    auto* e2 = reinterpret_cast<__ubuf__ float*>(kStrOffE2);
    auto* o3 = reinterpret_cast<__ubuf__ float*>(kStrOffO3);
    auto* e4 = reinterpret_cast<__ubuf__ float*>(kStrOffE4);
    RawOverlappedEnvEstrinF1D2(p0, p1, p2, p3, p4, p5, p6, p7, e0, o1, e2, o3, e4,
                               curDPtr, curIdxPtr, ubP4Tensor, reps, pOrder, r_c, r_min, negSpInvRc, invSpan);
    if (relMte2) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(curEv);
    }
    RawExpandNb8NdSafe(p0, p1, p2, p3, p4, p5, p6, p7, e0, o1, e2, o3, e4, reps);
}

__aicore__ inline void StreamPrefetchNext(
    const StrTilePlan& plan, int64_t ti, uint32_t curBuf, event_t nxtEv,
    const AscendC::GlobalTensor<float>& gmD, const AscendC::GlobalTensor<int32_t>& gmIdx,
    const AscendC::LocalTensor<float>& ubD0, const AscendC::LocalTensor<float>& ubD1,
    const AscendC::LocalTensor<int32_t>& ubIdx0, const AscendC::LocalTensor<int32_t>& ubIdx1)
{
    if (ti >= 1) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxtEv);
    }
    int64_t nxtBase = plan.sStart;
    uint32_t nxtSlots = 0U;
    GetStrTileBounds(plan, ti + 1, nxtBase, nxtSlots);
    if (curBuf == 0U) {
        CopyGmToUbF32(ubD1, gmD[static_cast<uint64_t>(nxtBase)], nxtSlots);
        CopyGmToUbS32(ubIdx1, gmIdx[static_cast<uint64_t>(nxtBase)], nxtSlots);
    } else {
        CopyGmToUbF32(ubD0, gmD[static_cast<uint64_t>(nxtBase)], nxtSlots);
        CopyGmToUbS32(ubIdx0, gmIdx[static_cast<uint64_t>(nxtBase)], nxtSlots);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxtEv);
}

__aicore__ inline void StreamRunLoop(
    const StrTilePlan& plan, const StrCoeffs& c, int32_t pOrder,
    float r_c, float r_min, float negSpInvRc, float invSpan,
    const AscendC::GlobalTensor<float>& gmD, const AscendC::GlobalTensor<int32_t>& gmIdx,
    const AscendC::GlobalTensor<float>& gmRbf)
{
    AscendC::LocalTensor<float> ubOut(AscendC::TPosition::VECCALC, kStrOffOut, 8U * kStrTile);
    AscendC::LocalTensor<float> ubD0(AscendC::TPosition::VECCALC, kStrOffD0, kStrTile);
    AscendC::LocalTensor<float> ubD1(AscendC::TPosition::VECCALC, kStrOffD1, kStrTile);
    AscendC::LocalTensor<int32_t> ubIdx0(AscendC::TPosition::VECCALC, kStrOffIdx0, kStrTile);
    AscendC::LocalTensor<int32_t> ubIdx1(AscendC::TPosition::VECCALC, kStrOffIdx1, kStrTile);
    AscendC::LocalTensor<float> ubP4Tensor(AscendC::TPosition::VECCALC, kStrOffP4, kStrTile);
    #pragma unroll 1
    for (int64_t ti = 0; ti < plan.numTiles; ++ti) {
        const uint32_t curBuf = static_cast<uint32_t>(ti & 1);
        const event_t curEv = (curBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
        int64_t curBase = plan.sStart;
        uint32_t curSlots = 0U;
        GetStrTileBounds(plan, ti, curBase, curSlots);
        const uint8_t reps = static_cast<uint8_t>((curSlots + 63U) >> 6U);
        if (ti + 1 < plan.numTiles) {
            StreamPrefetchNext(plan, ti, curBuf, (curBuf == 0U) ? EVENT_ID1 : EVENT_ID0,
                               gmD, gmIdx, ubD0, ubD1, ubIdx0, ubIdx1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(curEv);
        auto* curDPtr = reinterpret_cast<__ubuf__ float*>((curBuf == 0U) ? kStrOffD0 : kStrOffD1);
        auto* curIdxPtr = reinterpret_cast<__ubuf__ int32_t*>((curBuf == 0U) ? kStrOffIdx0 : kStrOffIdx1);
        if (pOrder == 5 && reps >= 14U) {
            StreamP5FastLo(curDPtr, curIdxPtr, c, reps, r_c, r_min, (ti + 2 < plan.numTiles), curEv);
            StreamP5FastHi(c, reps);
        } else {
            StreamComputeGeneral(curDPtr, curIdxPtr, ubP4Tensor, reps, pOrder, r_c, r_min,
                                 negSpInvRc, invSpan, (ti + 2 < plan.numTiles), curEv);
        }
        if (ti >= 1) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
        scatter_vnchwconv_b32(VA0, VA2, vnRep, (vnRep == 1U) ? 0U : 16U, (vnRep == 1U) ? 0U : 2U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbToGmF32(gmRbf[static_cast<uint64_t>(curBase) * 8ULL], ubOut, curSlots * 8U);
        if (ti + 1 < plan.numTiles) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

}  // namespace NsRadialBasis

__global__ __vector__ __attribute__((aligned(1024))) void rbf_stream_nb8_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, int64_t totalSlots, uint32_t grpPerCoreU, uint32_t packedPRem,
    float r_c, float r_min, float negSpInvRc, float invSpan, float cEnv5)
{
    using namespace NsRadialBasis;
    icache_preload(2);
    const int64_t blkIdx = static_cast<int64_t>(get_block_idx());
    const int64_t grpPerCore = static_cast<int64_t>(grpPerCoreU);
    const int64_t grpRem = static_cast<int64_t>(packedPRem >> 16U);
    const int64_t grpStart = blkIdx * grpPerCore + ((blkIdx < grpRem) ? blkIdx : grpRem);
    const int64_t sStart = grpStart * 16;
    int64_t sEnd = (grpStart + grpPerCore + ((blkIdx < grpRem) ? 1 : 0)) * 16;
    if (sEnd > totalSlots) sEnd = totalSlots;
    if (sStart >= sEnd) return;
    AscendC::GlobalTensor<float> gmD, gmRbf;
    AscendC::GlobalTensor<int32_t> gmIdx;
    gmD.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d));
    gmIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx));
    gmRbf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rbf));
    const int64_t mySlots = sEnd - sStart;
    const int64_t numTiles = (mySlots + static_cast<int64_t>(kStrTile) - 1) / static_cast<int64_t>(kStrTile);
    const int64_t last2Off = (numTiles - 2) * static_cast<int64_t>(kStrTile);
    const int64_t last2Tot = mySlots - last2Off;
    const bool splitLast2 = (numTiles >= 2 && (mySlots - (numTiles - 1) * static_cast<int64_t>(kStrTile)) < 896);
    const StrTilePlan plan{sStart, mySlots, numTiles, splitLast2, last2Off, last2Tot, ((last2Tot >> 1) + 63) & ~63LL};
    int64_t base0 = sStart;
    uint32_t cnt0 = 0U;
    GetStrTileBounds(plan, 0, base0, cnt0);
    AscendC::LocalTensor<float> ubD0(AscendC::TPosition::VECCALC, kStrOffD0, kStrTile);
    AscendC::LocalTensor<int32_t> ubIdx0(AscendC::TPosition::VECCALC, kStrOffIdx0, kStrTile);
    CopyGmToUbF32(ubD0, gmD[static_cast<uint64_t>(base0)], cnt0);
    CopyGmToUbS32(ubIdx0, gmIdx[static_cast<uint64_t>(base0)], cnt0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_ctrl(get_ctrl() & ~((3ULL << 6U) | (1ULL << 56U)));
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    const StrCoeffs c = InitStreamCoeffsAndVa(invSpan, cEnv5);
    StreamRunLoop(plan, c, static_cast<int32_t>(packedPRem & 0xFFFFU), r_c, r_min, negSpInvRc, invSpan, gmD, gmIdx, gmRbf);
    AscendC::PipeBarrier<PIPE_ALL>();
}
