/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_C4_H_
#define REVIN_NORM_C4_H_

#include "revin_norm_common.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Mix Sub-Engine 3: DualBatchFmaOp (C02: Static UB + Repeat=2 Fold + 2-Half MTE3)
// ============================================================================
class DualBatchFmaOp {
    struct C4Ub {
        __ubuf__ float*    xBuf;
        __ubuf__ float*    fX;
        __ubuf__ float*    fQ;
        __ubuf__ float*    mOut;
        __ubuf__ float*    sOut;
        __ubuf__ float*    vOut;
        __ubuf__ float*    iVec;
        __ubuf__ float*    bVec;
        __ubuf__ float*    i0Pat;
        __ubuf__ float*    i1Pat;
        __ubuf__ float*    b0Pat;
        __ubuf__ float*    b1Pat;
        __ubuf__ float*    cZero;
        __ubuf__ float*    cOne;
        __ubuf__ float*    tmpA;
        __ubuf__ float*    tmpB;
        __ubuf__ uint32_t* oLo8;
        __ubuf__ uint32_t* oHi8;
        __ubuf__ uint32_t* oDup0;
        __ubuf__ uint32_t* oDup1;
        __ubuf__ uint64_t* fMask;
        __ubuf__ uint64_t* sMask;

        __aicore__ __attribute__((always_inline)) inline C4Ub()
        {
            UbArena ub;
            xBuf  = ub.Alloc<float>(8192u);
            fX    = ub.Alloc<float>(4096u);
            fQ    = ub.Alloc<float>(4096u);
            mOut  = ub.AllocTight<float>(64u);
            sOut  = ub.AllocTight<float>(64u);
            vOut  = ub.AllocTight<float>(64u);
            iVec  = ub.AllocTight<float>(64u);
            bVec  = ub.AllocTight<float>(64u);
            i0Pat = ub.AllocTight<float>(64u);
            i1Pat = ub.AllocTight<float>(64u);
            b0Pat = ub.AllocTight<float>(64u);
            b1Pat = ub.AllocTight<float>(64u);
            cZero = ub.AllocTight<float>(64u);
            cOne  = ub.AllocTight<float>(64u);
            tmpA  = ub.AllocTight<float>(64u);
            tmpB  = ub.AllocTight<float>(64u);
            oLo8  = ub.AllocTight<uint32_t>(64u);
            oHi8  = ub.AllocTight<uint32_t>(64u);
            oDup0 = ub.AllocTight<uint32_t>(64u);
            oDup1 = ub.AllocTight<uint32_t>(64u);
            fMask = ub.AllocTight<uint64_t>(16u);
            sMask = ub.AllocTight<uint64_t>(16u);
        }
    };

    static __aicore__ __attribute__((cold, noinline)) void RepairC4(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t w, uint32_t L, uint64_t okMask, float eps)
    {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        const uint32_t bEl = L * 4u;
        const uint64_t xOff = static_cast<uint64_t>(w) * (2u * bEl);
        const uint64_t mOff = static_cast<uint64_t>(w) * 8u;

        UbArena ub;
        __ubuf__ float* xBuf = ub.Alloc<float>(8192u);
        __ubuf__ float* yBuf = ub.Alloc<float>(4096u);
        __ubuf__ float* mOut = ub.AllocTight<float>(64u);
        __ubuf__ float* sOut = ub.AllocTight<float>(64u);

        copy_gm_to_ubuf(
            xBuf, const_cast<__gm__ float*>(xG + xOff), 0, 1, static_cast<uint16_t>((2u * bEl) >> 3), 0, 0);
        copy_gm_to_ubuf(mOut, const_cast<__gm__ float*>(mG + mOff), 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(sOut, const_cast<__gm__ float*>(sG + mOff), 0, 1, 1, 0, 0);
        pipe_barrier(PIPE_ALL);

        for (uint32_t k = 0u; k < 2u; ++k) {
            __ubuf__ float* xk = xBuf + k * bEl;
            const uint64_t ykOff = xOff + static_cast<uint64_t>(k) * bEl;
            copy_gm_to_ubuf(yBuf, const_cast<__gm__ float*>(yG + ykOff), 0, 1, static_cast<uint16_t>(bEl >> 3), 0, 0);
            pipe_barrier(PIPE_ALL);
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t mc = k * 4u + c;
                if (((okMask >> mc) & 1ULL) == 0ULL) {
                    PipeUtil::NormalizeScalarChannel(xk + c, yBuf + c, L, 4u, eps, true, mOut + mc, sOut + mc);
                }
            }
            pipe_barrier(PIPE_ALL);
            copy_ubuf_to_gm(yG + ykOff, yBuf, 0, 1, static_cast<uint16_t>(bEl >> 3), 0, 0);
            pipe_barrier(PIPE_ALL);
        }
        copy_ubuf_to_gm(mG + mOff, mOut, 0, 1, 1, 0, 0);
        copy_ubuf_to_gm(sG + mOff, sOut, 0, 1, 1, 0, 0);
    }

    static __aicore__ __attribute__((cold, noinline)) void RunFallback(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const uint32_t nW = static_cast<uint32_t>(get_block_num()) * 2u;
        const uint32_t w = static_cast<uint32_t>(get_block_idx()) * 2u + static_cast<uint32_t>(get_subblockid());
        const uint32_t bEl = L * C;
        UbArena ub;
        __ubuf__ float* xBuf = ub.Alloc<float>(4096u);
        __ubuf__ float* yBuf = ub.Alloc<float>(4096u);
        __ubuf__ float* mBuf = ub.AllocTight<float>(256u);
        __ubuf__ float* sBuf = ub.AllocTight<float>(256u);
        for (uint32_t b = w; b < B; b += nW) {
            PipeUtil::LoadF32(xBuf, xG + static_cast<uint64_t>(b) * bEl, bEl);
            pipe_barrier(PIPE_ALL);
            for (uint32_t c = 0u; c < C; ++c) {
                PipeUtil::NormalizeScalarChannel(xBuf + c, yBuf + c, L, C, eps, false, mBuf + c, sBuf + c);
            }
            pipe_barrier(PIPE_ALL);
            PipeUtil::StoreF32(mG + static_cast<uint64_t>(b) * C, mBuf, C);
            PipeUtil::StoreF32(sG + static_cast<uint64_t>(b) * C, sBuf, C);
            PipeUtil::StoreF32(yG + static_cast<uint64_t>(b) * bEl, yBuf, bEl);
            pipe_barrier(PIPE_ALL);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void InitC4GatherTables(const C4Ub& u)
    {
        __ubuf__ uint64_t* lo64 = reinterpret_cast<__ubuf__ uint64_t*>(u.oLo8);
        __ubuf__ uint64_t* hi64 = reinterpret_cast<__ubuf__ uint64_t*>(u.oHi8);
        __ubuf__ uint64_t* d064 = reinterpret_cast<__ubuf__ uint64_t*>(u.oDup0);
        __ubuf__ uint64_t* d164 = reinterpret_cast<__ubuf__ uint64_t*>(u.oDup1);
        lo64[0] = 0ULL | (4ULL << 32);
        lo64[1] = 8ULL | (12ULL << 32);
        lo64[2] = 256ULL | (260ULL << 32);
        lo64[3] = 264ULL | (268ULL << 32);
        hi64[0] = 16ULL | (20ULL << 32);
        hi64[1] = 24ULL | (28ULL << 32);
        hi64[2] = 272ULL | (276ULL << 32);
        hi64[3] = 280ULL | (284ULL << 32);
        d064[0] = 0ULL | (4ULL << 32);
        d064[1] = 8ULL | (12ULL << 32);
        d064[2] = 0ULL | (4ULL << 32);
        d064[3] = 8ULL | (12ULL << 32);
        d164[0] = 16ULL | (20ULL << 32);
        d164[1] = 24ULL | (28ULL << 32);
        d164[2] = 16ULL | (20ULL << 32);
        d164[3] = 24ULL | (28ULL << 32);
    }

    static __aicore__ __attribute__((always_inline)) inline void ReduceC4Tree(const C4Ub& u, uint32_t half)
    {
        if (__builtin_expect(half == 1024u, 1)) {
            vadd(u.fX, u.fX, u.fX + 512u, 8, 1, 1, 1, 8, 8, 8);
            vadd(u.fX + 1024u, u.fX + 1024u, u.fX + 1536u, 8, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ, u.fQ, u.fQ + 512u, 8, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ + 1024u, u.fQ + 1024u, u.fQ + 1536u, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(u.fX, u.fX, u.fX + 256u, 4, 1, 1, 1, 8, 8, 8);
            vadd(u.fX + 1024u, u.fX + 1024u, u.fX + 1280u, 4, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ, u.fQ, u.fQ + 256u, 4, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ + 1024u, u.fQ + 1024u, u.fQ + 1280u, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(u.fX, u.fX, u.fX + 128u, 2, 1, 1, 1, 8, 8, 8);
            vadd(u.fX + 1024u, u.fX + 1024u, u.fX + 1152u, 2, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ, u.fQ, u.fQ + 128u, 2, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ + 1024u, u.fQ + 1024u, u.fQ + 1152u, 2, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(u.fX, u.fX, u.fX + 64u, 1, 1, 1, 1, 8, 8, 8);
            vadd(u.fX + 64u, u.fX + 1024u, u.fX + 1088u, 1, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ, u.fQ, u.fQ + 64u, 1, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ + 64u, u.fQ + 1024u, u.fQ + 1088u, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            return;
        }
        uint32_t cur = half;
        while (cur > 128u) {
            const uint32_t step = cur >> 1;
            const uint8_t sRep = static_cast<uint8_t>(step >> 6);
            vadd(u.fX, u.fX, u.fX + step, sRep, 1, 1, 1, 8, 8, 8);
            vadd(u.fX + half, u.fX + half, u.fX + half + step, sRep, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ, u.fQ, u.fQ + step, sRep, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ + half, u.fQ + half, u.fQ + half + step, sRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            cur = step;
        }
        if (cur == 128u) {
            vadd(u.fX, u.fX, u.fX + 64u, 1, 1, 1, 1, 8, 8, 8);
            vadd(u.fX + 64u, u.fX + half, u.fX + half + 64u, 1, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ, u.fQ, u.fQ + 64u, 1, 1, 1, 1, 8, 8, 8);
            vadd(u.fQ + 64u, u.fQ + half, u.fQ + half + 64u, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ReduceC4Final8(const C4Ub& u)
    {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadd(u.fX, u.fX, u.fX + 32u, 2, 1, 1, 1, 8, 8, 8);
        vadd(u.fQ, u.fQ, u.fQ + 32u, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadd(u.fX, u.fX, u.fX + 16u, 2, 1, 1, 1, 8, 8, 8);
        vadd(u.fQ, u.fQ, u.fQ + 16u, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFULL);
        vadd(u.fX, u.fX, u.fX + 8u, 2, 1, 1, 1, 8, 8, 8);
        vadd(u.fQ, u.fQ, u.fQ + 8u, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        const uintptr_t fxA = reinterpret_cast<uintptr_t>(u.fX);
        const uintptr_t fqA = reinterpret_cast<uintptr_t>(u.fQ);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.mOut), u.oLo8, fxA, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.tmpA), u.oHi8, fxA, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.vOut), u.oLo8, fqA, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.tmpB), u.oHi8, fqA, 8, 1);
        pipe_barrier(PIPE_V);
        vadd(u.mOut, u.mOut, u.tmpA, 1, 1, 1, 1, 8, 8, 8);
        vadd(u.vOut, u.vOut, u.tmpB, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void BroadcastAndFmaC4(
        const C4Ub& u, __gm__ float* yG, uint64_t xOff, uint32_t bEl)
    {
        const uint8_t rep8 = static_cast<uint8_t>(bEl >> 6);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.i0Pat), u.oDup0, reinterpret_cast<uintptr_t>(u.iVec), 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.i1Pat), u.oDup1, reinterpret_cast<uintptr_t>(u.iVec), 8, 1);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.b0Pat), u.oDup0, reinterpret_cast<uintptr_t>(u.bVec), 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.b1Pat), u.oDup1, reinterpret_cast<uintptr_t>(u.bVec), 8, 1);
        pipe_barrier(PIPE_V);

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vmadd(u.xBuf, u.i0Pat, u.b0Pat, rep8, 1, 0, 0, 8, 0, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        vmadd(u.xBuf + bEl, u.i1Pat, u.b1Pat, rep8, 1, 0, 0, 8, 0, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(yG + xOff, u.xBuf, 0, 1, static_cast<uint16_t>(bEl >> 3), 0, 0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(yG + xOff + bEl, u.xBuf + bEl, 0, 1, static_cast<uint16_t>(bEl >> 3), 0, 0);
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputeC4StatsAndStore(
        const C4Ub& u, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint64_t xOff, uint64_t mOff, uint32_t L, uint32_t bEl, float eps)
    {
        float invL = PipeUtil::SafeRcpU32(L);
        vmuls(u.mOut, u.mOut, invL, 1, 1, 1, 8, 8);
        vmuls(u.vOut, u.vOut, invL, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        pipe_barrier(PIPE_V);

        vsub(u.bVec, u.cZero, u.mOut, 1, 1, 1, 1, 8, 8, 8);
        vmul(u.tmpA, u.mOut, u.mOut, 1, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), u.mOut, u.mOut, 1, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(mG + mOff, u.mOut, 0, 1, 1, 0, 0);
        pipe_barrier(PIPE_V);

        vsub(u.vOut, u.vOut, u.tmpA, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(u.vOut, u.vOut, u.cZero, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(u.tmpB, u.vOut, 2048.0f, 1, 1, 1, 8, 8);
        vsqrt(u.sOut, u.vOut, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_V);
        vcmpv_ge(reinterpret_cast<__ubuf__ uint8_t*>(u.sMask), u.tmpB, u.tmpA, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        vadds(u.tmpA, u.sOut, eps, 1, 1, 1, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(sG + mOff, u.sOut, 0, 1, 1, 0, 0);
        pipe_barrier(PIPE_V);

        vdiv(u.iVec, u.cOne, u.tmpA, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(u.bVec, u.bVec, u.iVec, 1, 1, 1, 1, 8, 8, 8);
        BroadcastAndFmaC4(u, yG, xOff, bEl);
    }

public:
    __aicore__ __attribute__((always_inline)) inline void Run(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const uint32_t nW = static_cast<uint32_t>(get_block_num()) * 2u;
        const uint32_t w = static_cast<uint32_t>(get_block_idx()) * 2u + static_cast<uint32_t>(get_subblockid());
        const uint32_t bEl = L * C;
        const bool isPow2C4 = (C == 4u && ((bEl & (bEl - 1u)) == 0u) && bEl >= 128u && bEl <= 4096u);
        const bool fastPath = (isPow2C4 && (nW * 2u == B) && eps > 0.0f);
        if (__builtin_expect(!fastPath, 0)) {
            RunFallback(xG, yG, mG, sG, B, L, C, eps);
            return;
        }

        const uint32_t half = bEl >> 1;
        const uint8_t halfRep = static_cast<uint8_t>(half >> 6);
        C4Ub u;
        const uint64_t xOff = static_cast<uint64_t>(w) * (2u * bEl);
        const uint64_t mOff = static_cast<uint64_t>(w) * 8u;
        copy_gm_to_ubuf(
            u.xBuf, const_cast<__gm__ float*>(xG + xOff), 0, 1, static_cast<uint16_t>((2u * bEl) >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);
        InitC4GatherTables(u);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vmul(u.fQ, u.xBuf, u.xBuf, halfRep, 1, 1, 1, 8, 8, 8);
        vmul(u.fQ + half, u.xBuf + bEl, u.xBuf + bEl, halfRep, 1, 1, 1, 8, 8, 8);
        vadd(u.fX, u.xBuf, u.xBuf + half, halfRep, 1, 1, 1, 8, 8, 8);
        vadd(u.fX + half, u.xBuf + bEl, u.xBuf + bEl + half, halfRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(u.fQ, u.xBuf + half, u.xBuf + half, halfRep, 1, 1, 1, 8, 8, 8);
        vmla(u.fQ + half, u.xBuf + bEl + half, u.xBuf + bEl + half, halfRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        ReduceC4Tree(u, half);
        ReduceC4Final8(u);
        ComputeC4StatsAndStore(u, yG, mG, sG, xOff, mOff, L, bEl, eps);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        const uint64_t okMask = (u.fMask[0] & u.sMask[0]) & 0xFFULL;
        if (__builtin_expect(okMask != 0xFFULL, 0)) {
            RepairC4(xG, yG, mG, sG, w, L, okMask, eps);
        }
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_C4_H_
