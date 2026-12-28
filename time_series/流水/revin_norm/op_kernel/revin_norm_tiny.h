/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_TINY_H_
#define REVIN_NORM_TINY_H_

#include "revin_norm_common.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Mix Sub-Engine 1: TinyHorizonOp (Non-Affine Leaf MODE=0: L==1/2/3 Fast!)
// ============================================================================
class TinyHorizonOp {
    struct TinyUb {
        __ubuf__ float*    xBuf;
        __ubuf__ float*    yBuf;
        __ubuf__ float*    mBuf;
        __ubuf__ float*    sBuf;
        __ubuf__ float*    stepX;
        __ubuf__ float*    cleanX;
        __ubuf__ float*    validW;
        __ubuf__ float*    normX;
        __ubuf__ float*    p01;
        __ubuf__ float*    p12;
        __ubuf__ float*    p20;
        __ubuf__ float*    k01;
        __ubuf__ float*    k12;
        __ubuf__ float*    k20;
        __ubuf__ float*    accS;
        __ubuf__ float*    accN;
        __ubuf__ float*    rcpN;
        __ubuf__ float*    invB;
        __ubuf__ float*    cZero;
        __ubuf__ float*    cOne;
        __ubuf__ uint32_t* gatherTab;
        __ubuf__ uint32_t* pOut;
        __ubuf__ uint64_t* fMask;

        __aicore__ __attribute__((always_inline)) inline TinyUb()
        {
            UbArena ub;
            xBuf      = ub.AllocTight<float>(64u);
            yBuf      = ub.AllocTight<float>(64u);
            mBuf      = ub.AllocTight<float>(64u);
            sBuf      = ub.AllocTight<float>(64u);
            stepX     = ub.AllocTight<float>(64u);
            cleanX    = ub.AllocTight<float>(64u);
            validW    = ub.AllocTight<float>(64u);
            normX     = ub.AllocTight<float>(64u);
            p01       = ub.AllocTight<float>(64u);
            p12       = ub.AllocTight<float>(64u);
            p20       = ub.AllocTight<float>(64u);
            k01       = ub.AllocTight<float>(64u);
            k12       = ub.AllocTight<float>(64u);
            k20       = ub.AllocTight<float>(64u);
            accS      = ub.AllocTight<float>(64u);
            accN      = ub.AllocTight<float>(64u);
            rcpN      = ub.AllocTight<float>(64u);
            invB      = ub.AllocTight<float>(64u);
            cZero     = ub.AllocTight<float>(64u);
            cOne      = ub.AllocTight<float>(64u);
            gatherTab = ub.AllocTight<uint32_t>(64u);
            pOut      = ub.AllocTight<uint32_t>(64u);
            fMask     = ub.AllocTight<uint64_t>(8u);
        }
    };

    static __aicore__ __attribute__((cold, noinline)) void RunScalarL23(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const uint32_t tot = B * L * C;
        const uint32_t mcN = B * C;
        UbArena ub;
        __ubuf__ float* xBuf = ub.Alloc<float>((tot + 63u) & ~63u);
        __ubuf__ float* yBuf = ub.Alloc<float>((tot + 63u) & ~63u);
        __ubuf__ float* mBuf = ub.AllocTight<float>((mcN + 63u) & ~63u);
        __ubuf__ float* sBuf = ub.AllocTight<float>((mcN + 63u) & ~63u);
        PipeUtil::LoadF32(xBuf, xG, tot);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t base = b * L * C;
            for (uint32_t c = 0u; c < C; ++c) {
                const uint32_t mc = b * C + c;
                PipeUtil::NormalizeScalarChannel(
                    xBuf + base + c, yBuf + base + c, L, C, eps, false, mBuf + mc, sBuf + mc);
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, mBuf, mcN);
        PipeUtil::StoreF32(sG, sBuf, mcN);
        PipeUtil::StoreF32(yG, yBuf, tot);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunHorizon1(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG, uint32_t tot)
    {
        __ubuf__ float* xBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(0u));
        __ubuf__ float* yBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(32832u));
        PipeUtil::LoadF32(xBuf, xG, tot);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        uint8_t nRep = static_cast<uint8_t>((tot + 63u) >> 6);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vsub(yBuf, xBuf, xBuf, nRep, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, xBuf, tot);
        PipeUtil::StoreF32(sG, yBuf, tot);
        PipeUtil::StoreF32(yG, yBuf, tot);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunTot2(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG, float eps)
    {
        __ubuf__ float* xBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(0u));
        __ubuf__ float* yBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(32u));
        __ubuf__ float* mBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(64u));
        __ubuf__ float* sBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(96u));
        copy_gm_to_ubuf(xBuf, const_cast<__gm__ float*>(xG), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const float qnan = PipeUtil::QuietNaN();
        const float a0 = xBuf[0];
        const float a1 = xBuf[1];
        const bool f0 = (a0 == a0);
        const bool f1 = (a1 == a1);
        if (f0 && f1) {
            const float m = 0.5f * (a0 + a1);
            const float d0 = a0 - m;
            const float d1 = a1 - m;
            const float sd = (d0 >= 0.0f) ? d0 : -d0;
            const float inv = (sd == 0.0f && eps == 0.0f) ? 0.0f : PipeUtil::SafeRcpF32(sd + eps);
            mBuf[0] = m;
            sBuf[0] = sd;
            yBuf[0] = d0 * inv;
            yBuf[1] = d1 * inv;
        } else if (f0) {
            mBuf[0] = a0; sBuf[0] = 0.0f; yBuf[0] = 0.0f; yBuf[1] = qnan;
        } else if (f1) {
            mBuf[0] = a1; sBuf[0] = 0.0f; yBuf[0] = qnan; yBuf[1] = 0.0f;
        } else {
            mBuf[0] = qnan; sBuf[0] = qnan; yBuf[0] = qnan; yBuf[1] = qnan;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ void*>(yG), reinterpret_cast<__ubuf__ void*>(yBuf), 0, 1, 8u, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ void*>(mG), reinterpret_cast<__ubuf__ void*>(mBuf), 0, 1, 4u, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ void*>(sG), reinterpret_cast<__ubuf__ void*>(sBuf), 0, 1, 4u, 0, 0, 0, 0);
    }

    static __aicore__ __attribute__((always_inline)) inline void InitPackedL23Tables(
        const TinyUb& u, uint32_t B, uint32_t L, uint32_t C)
    {
        if (C == 2u) {
            __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(u.gatherTab);
            __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(u.pOut);
            const uint32_t bStep = L * 8u;
            for (uint32_t b = 0u; b < B; ++b) {
                const uint64_t bOff = static_cast<uint64_t>(b * bStep);
                const uint64_t mcB = static_cast<uint64_t>(b * 8u);
                g64[b] = bOff | ((bOff + 4ULL) << 32);
                g64[4u + b] = (bOff + 8ULL) | ((bOff + 12ULL) << 32);
                p64[b * L] = mcB | ((mcB + 4ULL) << 32);
                p64[b * L + 1u] = (32ULL + mcB) | ((36ULL + mcB) << 32);
                if (L == 3u) {
                    g64[8u + b] = (bOff + 16ULL) | ((bOff + 20ULL) << 32);
                    p64[b * L + 2u] = (64ULL + mcB) | ((68ULL + mcB) << 32);
                }
            }
            return;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t c = 0u; c < C; ++c) {
                const uint32_t mc = b * C + c;
                const uint32_t i0 = b * L * C + c;
                for (uint32_t t = 0u; t < L; ++t) {
                    u.gatherTab[t * 8u + mc] = (i0 + t * C) * 4u;
                    u.pOut[i0 + t * C] = (t * 8u + mc) * 4u;
                }
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunPackedL2(
        const TinyUb& u, __gm__ float* mG, __gm__ float* sG,
        uint32_t mcN, uint64_t laneMask, uint64_t spanMask, float eps)
    {
        vadd(u.accS, u.cleanX, u.cleanX + 8u, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.accN, u.validW, u.validW + 8u, 1, 1, 1, 1, 8, 8, 8);
        vsub(u.p01, u.cleanX, u.cleanX + 8u, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.k01, u.validW, u.validW + 8u, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vdiv(u.rcpN, u.cOne, u.accN, 1, 1, 1, 1, 8, 8, 8);
        vabs(u.p01, u.p01, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.mBuf, u.accS, u.rcpN, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        vmul(u.p01, u.p01, u.k01, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.sBuf, u.p01, u.rcpN, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        set_vector_mask(0ULL, spanMask);
        vsub(u.normX, u.stepX, u.mBuf, 1, 1, 1, 0, 8, 8, 0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, u.mBuf, mcN);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, laneMask);
        PipeUtil::StoreStdAndComputeInv(sG, u.sBuf, u.sBuf, u.p12, u.invB, u.cOne, u.cZero, u.fMask, mcN, eps);
        set_vector_mask(0ULL, spanMask);
        vmul(u.normX, u.normX, u.invB, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunPackedL3(
        const TinyUb& u, __gm__ float* mG, __gm__ float* sG,
        uint32_t mcN, uint64_t laneMask, uint64_t spanMask, float eps)
    {
        vsub(u.p01, u.cleanX, u.cleanX + 8u, 1, 1, 1, 1, 8, 8, 8);
        vsub(u.p12, u.cleanX + 8u, u.cleanX + 16u, 1, 1, 1, 1, 8, 8, 8);
        vsub(u.p20, u.cleanX + 16u, u.cleanX, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.k01, u.validW, u.validW + 8u, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.k12, u.validW + 8u, u.validW + 16u, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.k20, u.validW + 16u, u.validW, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.accS, u.cleanX, u.cleanX + 8u, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.accN, u.validW, u.validW + 8u, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.p01, u.p01, u.p01, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.p12, u.p12, u.p12, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.p20, u.p20, u.p20, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.accS, u.accS, u.cleanX + 16u, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.accN, u.accN, u.validW + 16u, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.p01, u.p01, u.k01, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.p12, u.p12, u.k12, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.p20, u.p20, u.k20, 1, 1, 1, 1, 8, 8, 8);
        vdiv(u.rcpN, u.cOne, u.accN, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.mBuf, u.accS, u.rcpN, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        vadd(u.p01, u.p01, u.p12, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(u.p01, u.p01, u.p20, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, spanMask);
        vsub(u.normX, u.stepX, u.mBuf, 1, 1, 1, 0, 8, 8, 0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, u.mBuf, mcN);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, laneMask);
        vsqrt(u.p01, u.p01, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(u.sBuf, u.p01, u.rcpN, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_V);

        PipeUtil::StoreStdAndComputeInv(sG, u.sBuf, u.sBuf, u.p12, u.invB, u.cOne, u.cZero, u.fMask, mcN, eps);
        set_vector_mask(0ULL, spanMask);
        vmul(u.normX, u.normX, u.invB, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunPackedL23(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const uint32_t tot = B * L * C;
        const uint32_t mcN = B * C;
        TinyUb u;
        PipeUtil::LoadF32(u.xBuf, xG, tot);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        const uint64_t laneMask = (1ULL << mcN) - 1ULL;
        const uint64_t spanMask = (L == 2u)
            ? (laneMask | (laneMask << 8))
            : (laneMask | (laneMask << 8) | (laneMask << 16));
        set_vector_mask(0ULL, spanMask);
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);

        InitPackedL23Tables(u, B, L, C);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.stepX), u.gatherTab, reinterpret_cast<uintptr_t>(u.xBuf), 8, 1);
        pipe_barrier(PIPE_V);
        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), u.stepX, u.stepX, 1, 1, 1, 1, 8, 8, 8);
        set_cmpmask(u.cZero);
        pipe_barrier(PIPE_V);
        vsel(u.cleanX, u.stepX, reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), 1, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.validW, u.cOne, reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), 1, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, laneMask);
        if (L == 2u) {
            RunPackedL2(u, mG, sG, mcN, laneMask, spanMask, eps);
        } else {
            RunPackedL3(u, mG, sG, mcN, laneMask, spanMask, eps);
        }

        PipeUtil::MaskLanes(tot);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.yBuf), u.pOut, reinterpret_cast<uintptr_t>(u.normX), 8, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        PipeUtil::StoreF32(yG, u.yBuf, tot);
    }

public:
    __aicore__ __attribute__((always_inline)) inline void Run(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const uint32_t tot = B * L * C;
        const uint32_t mcN = B * C;
        if (L == 1u) {
            RunHorizon1(xG, yG, mG, sG, tot);
            return;
        }
        if (tot == 2u && L == 2u) {
            RunTot2(xG, yG, mG, sG, eps);
            return;
        }
        if (__builtin_expect(mcN > 8u || tot > 64u, 0)) {
            RunScalarL23(xG, yG, mG, sG, B, L, C, eps);
            return;
        }
        RunPackedL23(xG, yG, mG, sG, B, L, C, eps);
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_TINY_H_
