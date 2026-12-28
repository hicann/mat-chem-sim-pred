/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_SPLIT_H_
#define REVIN_NORM_SPLIT_H_

#include "revin_norm_common.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Die-Split Engine: SeqSplitFmaC64Op
// ============================================================================
class SeqSplitFmaC64Op {
    struct SplitAssign {
        uint32_t strips;
        uint32_t baseR;
        uint32_t remR;
        uint32_t b;
        uint32_t s;
    };

    struct SplitUb {
        __ubuf__ float* xBuf;
        __ubuf__ float* sumBuf;
        __ubuf__ float* sqBuf;
        __ubuf__ float* locOut;
        __ubuf__ float* mGlob;
        __ubuf__ float* sGlob;
        __ubuf__ float* invV;
        __ubuf__ float* biasV;
        __ubuf__ float* tmp0;
        __ubuf__ float* cZero;
        __ubuf__ float* cOne;

        __aicore__ __attribute__((always_inline)) inline SplitUb()
        {
            UbArena ub;
            xBuf   = ub.Alloc<float>(416u * 64u);
            sumBuf = ub.Alloc<float>(104u * 64u);
            sqBuf  = ub.Alloc<float>(104u * 64u);
            locOut = ub.AllocTight<float>(128u);
            mGlob  = ub.AllocTight<float>(64u);
            sGlob  = ub.AllocTight<float>(64u);
            invV   = ub.AllocTight<float>(64u);
            biasV  = ub.AllocTight<float>(64u);
            tmp0   = ub.AllocTight<float>(64u);
            cZero  = ub.AllocTight<float>(64u);
            cOne   = ub.AllocTight<float>(64u);
        }
    };

    static __aicore__ __attribute__((always_inline)) inline SplitAssign ComputeAssign(
        uint32_t nW, uint32_t bid, uint32_t B, uint32_t L)
    {
        SplitAssign a;
        if (__builtin_expect(nW == 20u && B == 2u, 1)) {
            a.strips = 10u;
            a.baseR = L / 10u;
            a.remR = L % 10u;
            a.b = (bid >= 10u) ? 1u : 0u;
            a.s = (bid >= 10u) ? (bid - 10u) : bid;
            return a;
        }
        a.strips = PipeUtil::SafeDivU32(nW, B);
        if (a.strips > 16u) {
            a.strips = 16u;
        }
        a.baseR = PipeUtil::SafeDivU32(L, a.strips);
        a.remR = PipeUtil::SafeModU32(L, a.strips);
        a.b = PipeUtil::SafeDivU32(bid, a.strips);
        a.s = PipeUtil::SafeModU32(bid, a.strips);
        return a;
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadAndReduceLocal(
        const SplitUb& u, __gm__ const float* xG, uint64_t sOff,
        uint32_t q0, uint32_t q1, uint32_t h0, uint32_t q2, uint32_t q3)
    {
        copy_gm_to_ubuf(u.xBuf, const_cast<__gm__ float*>(xG + sOff), 0, 1, static_cast<uint16_t>(q0 * 8u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(
            u.xBuf + q0 * 64u, const_cast<__gm__ float*>(xG + sOff + static_cast<uint64_t>(q0) * 64u),
            0, 1, static_cast<uint16_t>(q1 * 8u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf(
            u.xBuf + h0 * 64u, const_cast<__gm__ float*>(xG + sOff + static_cast<uint64_t>(h0) * 64u),
            0, 1, static_cast<uint16_t>(q2 * 8u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        copy_gm_to_ubuf(
            u.xBuf + (h0 + q2) * 64u, const_cast<__gm__ float*>(xG + sOff + static_cast<uint64_t>(h0 + q2) * 64u),
            0, 1, static_cast<uint16_t>(q3 * 8u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vmul(u.sqBuf, u.xBuf, u.xBuf, static_cast<uint8_t>(q0), 1, 1, 1, 8, 8, 8);

        __ubuf__ float* p1 = u.xBuf + q0 * 64u;
        __ubuf__ float* p2 = u.xBuf + h0 * 64u;
        __ubuf__ float* p3 = u.xBuf + (h0 + q2) * 64u;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vadd(u.sumBuf, u.xBuf, p1, static_cast<uint8_t>(q1), 1, 1, 1, 8, 8, 8);
        if (q0 > q1) {
            vadds(u.sumBuf + q1 * 64u, u.xBuf + q1 * 64u, 0.0f, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vmla(u.sqBuf, p1, p1, static_cast<uint8_t>(q1), 1, 1, 1, 8, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        pipe_barrier(PIPE_V);
        vadd(u.sumBuf, u.sumBuf, p2, static_cast<uint8_t>(q2), 1, 1, 1, 8, 8, 8);
        vmla(u.sqBuf, p2, p2, static_cast<uint8_t>(q2), 1, 1, 1, 8, 8, 8);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        pipe_barrier(PIPE_V);
        vadd(u.sumBuf, u.sumBuf, p3, static_cast<uint8_t>(q3), 1, 1, 1, 8, 8, 8);
        vmla(u.sqBuf, p3, p3, static_cast<uint8_t>(q3), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void FoldLocalAndPublish(
        const SplitUb& u, __gm__ float* headScratch, uint32_t q0, uint32_t s)
    {
        uint32_t cur = q0;
        while (cur > 2u) {
            const uint32_t step = cur >> 1;
            const uint32_t rem = cur - step;
            vadd(u.sumBuf, u.sumBuf, u.sumBuf + rem * 64u, static_cast<uint8_t>(step), 1, 1, 1, 8, 8, 8);
            vadd(u.sqBuf, u.sqBuf, u.sqBuf + rem * 64u, static_cast<uint8_t>(step), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            cur = rem;
        }
        vadd(u.locOut, u.sumBuf, u.sumBuf + 64u, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.locOut + 64u, u.sqBuf, u.sqBuf + 64u, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        copy_ubuf_to_gm(headScratch + static_cast<uint64_t>(s) * 128u, u.locOut, 0, 1, 16, 0, 0);
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
        AscendC::CrossCoreWaitFlag(6);
    }

    static __aicore__ __attribute__((always_inline)) inline void GatherAndReduceStrips(
        const SplitUb& u, __gm__ float* headScratch, uint32_t strips)
    {
        __ubuf__ float* gather = u.sumBuf;
        copy_gm_to_ubuf(gather, headScratch, 0, 1, static_cast<uint16_t>(strips * 16u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(7);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        uint32_t cur = strips;
        while (cur > 1u) {
            const uint32_t step = cur >> 1;
            const uint32_t rem = cur - step;
            vadd(gather, gather, gather + rem * 128u, static_cast<uint8_t>(step * 2u), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            cur = rem;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputeGlobalStats(
        const SplitUb& u, __gm__ float* mG, __gm__ float* sG,
        uint32_t b, uint32_t s, uint32_t L, float eps)
    {
        __ubuf__ float* gather = u.sumBuf;
        float invL = PipeUtil::SafeRcpU32(L);
        vmuls(u.mGlob, gather, invL, 1, 1, 1, 8, 8);
        vmuls(u.tmp0, gather + 64u, invL, 1, 1, 1, 8, 8);
        if (s == 0u) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        }
        pipe_barrier(PIPE_V);

        vmul(u.invV, u.mGlob, u.mGlob, 1, 1, 1, 1, 8, 8, 8);
        if (s == 0u) {
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            copy_ubuf_to_gm(mG + static_cast<uint64_t>(b) * 64u, u.mGlob, 0, 1, 8, 0, 0);
        }
        pipe_barrier(PIPE_V);

        vsub(u.tmp0, u.tmp0, u.invV, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(u.tmp0, u.tmp0, u.cZero, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsqrt(u.sGlob, u.tmp0, 1, 1, 1, 8, 8);
        if (s == 0u) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        }
        pipe_barrier(PIPE_V);

        vadds(u.tmp0, u.sGlob, eps, 1, 1, 1, 8, 8);
        if (s == 0u) {
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            copy_ubuf_to_gm(sG + static_cast<uint64_t>(b) * 64u, u.sGlob, 0, 1, 8, 0, 0);
        }
        pipe_barrier(PIPE_V);
        vdiv(u.invV, u.cOne, u.tmp0, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(u.tmp0, u.mGlob, u.invV, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(u.biasV, u.cZero, u.tmp0, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void FmaAndStoreSeg(
        const SplitUb& u, __gm__ float* yG, uint64_t sOff, uint32_t rowOff, uint32_t rows, event_t ev)
    {
        __ubuf__ float* seg = u.xBuf + rowOff * 64u;
        vmadd(seg, u.invV, u.biasV, static_cast<uint8_t>(rows), 1, 1, 1, 8, 0, 0);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(
            yG + sOff + static_cast<uint64_t>(rowOff) * 64u, seg, 0, 1, static_cast<uint16_t>(rows * 8u), 0, 0);
    }

    static __aicore__ __attribute__((always_inline)) inline void FmaAndStoreAllSegs(
        const SplitUb& u, __gm__ float* yG, uint64_t sOff, uint32_t s,
        uint32_t q0, uint32_t q1, uint32_t h0, uint32_t q2, uint32_t q3)
    {
        const uint32_t q3a = 32u;
        const uint32_t q3b = q3 - q3a;
        FmaAndStoreSeg(u, yG, sOff, h0 + q2 + q3b, q3a, EVENT_ID0);
        FmaAndStoreSeg(u, yG, sOff, h0 + q2, q3b, EVENT_ID1);
        FmaAndStoreSeg(u, yG, sOff, h0, q2, EVENT_ID2);
        FmaAndStoreSeg(u, yG, sOff, q0, q1, EVENT_ID3);

        vmadd(u.xBuf, u.invV, u.biasV, static_cast<uint8_t>(q0), 1, 1, 1, 8, 0, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        if (s == 0u) {
            AscendC::CrossCoreWaitFlag(7);
        }
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        copy_ubuf_to_gm(yG + sOff, u.xBuf, 0, 1, static_cast<uint16_t>(q0 * 8u), 0, 0);
        if (s != 0u) {
            AscendC::CrossCoreWaitFlag(7);
        }
    }

public:
    __aicore__ __attribute__((always_inline)) inline void Run(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, float eps)
    {
        const SplitAssign a = ComputeAssign(
            static_cast<uint32_t>(get_block_num()), static_cast<uint32_t>(get_block_idx()), B, L);
        if (a.b >= B) {
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
            AscendC::CrossCoreWaitFlag(6);
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
            AscendC::CrossCoreWaitFlag(7);
            return;
        }

        const uint32_t r0 = a.s * a.baseR + ((a.s < a.remR) ? a.s : a.remR);
        const uint32_t rCnt = a.baseR + ((a.s < a.remR) ? 1u : 0u);
        const uint32_t h0 = (rCnt + 1u) >> 1;
        const uint32_t h1 = rCnt - h0;
        const uint32_t q0 = (h0 + 1u) >> 1;
        const uint32_t q1 = h0 - q0;
        const uint32_t q2 = (h1 + 1u) >> 1;
        const uint32_t q3 = h1 - q2;
        const uint64_t bBase = static_cast<uint64_t>(a.b) * L * 64u;
        const uint64_t sOff = bBase + static_cast<uint64_t>(r0) * 64u;
        __gm__ float* headScratch = yG + bBase;

        SplitUb u;
        LoadAndReduceLocal(u, xG, sOff, q0, q1, h0, q2, q3);
        FoldLocalAndPublish(u, headScratch, q0, a.s);
        GatherAndReduceStrips(u, headScratch, a.strips);
        ComputeGlobalStats(u, mG, sG, a.b, a.s, L, eps);
        FmaAndStoreAllSegs(u, yG, sOff, a.s, q0, q1, h0, q2, q3);
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_SPLIT_H_
