/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_COMPACT_H_
#define REVIN_NORM_COMPACT_H_

#include "revin_norm_packed.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Mix Sub-Engine 2: CompactVecOp (Compact Leaf MODE=1: Hot C==2 + Packed!)
// ============================================================================
class CompactVecOp {
    static __aicore__ __attribute__((cold, noinline)) void RunScalarFallback(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const uint32_t bLen = L * C;
        const uint32_t tot = B * bLen;
        const uint32_t mcN = B * C;
        UbArena ub;
        __ubuf__ float* xBuf = ub.Alloc<float>(512u);
        __ubuf__ float* yBuf = ub.Alloc<float>(512u);
        __ubuf__ float* mBuf = ub.AllocTight<float>(64u);
        __ubuf__ float* sBuf = ub.AllocTight<float>(64u);
        PipeUtil::LoadF32(xBuf, xG, tot);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t bOff = b * bLen;
            for (uint32_t c = 0u; c < C; ++c) {
                const uint32_t mc = b * C + c;
                PipeUtil::NormalizeScalarChannel(
                    xBuf + bOff + c, yBuf + bOff + c, L, C, eps, false, mBuf + mc, sBuf + mc);
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, mBuf, mcN);
        PipeUtil::StoreF32(sG, sBuf, mcN);
        PipeUtil::StoreF32(yG, yBuf, tot);
    }

    static __aicore__ __attribute__((always_inline)) inline void ReduceC2Means(
        const PackedBufs& u, __ubuf__ float* mEO, const PackedParams& p)
    {
        const uint32_t halfTot = p.B * p.L;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(p.tot));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(u.eoBuf),
                  reinterpret_cast<__ubuf__ uint32_t*>(u.xBuf),
                  reinterpret_cast<__ubuf__ uint32_t*>(u.fMask), 1, 1, 1, 8, 1);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(u.eoBuf + halfTot),
                  reinterpret_cast<__ubuf__ uint32_t*>(u.xBuf),
                  reinterpret_cast<__ubuf__ uint32_t*>(u.fMask), 1, 1, 2, 8, 1);
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        pipe_barrier(PIPE_V);

        vmul(u.cBuf, u.eoBuf, u.eoBuf, p.totR, 1, 1, 1, 8, 8, 8);
        vcgadd(mEO, u.eoBuf, p.totR, 1, 1, 8);
        pipe_barrier(PIPE_V);

        vcgadd(u.vTmp, u.cBuf, p.totR, 1, 1, 8);
        if (p.L == 32u) {
            set_vector_mask(0ULL, (1ULL << (p.mcN * 4u)) - 1ULL);
            vcpadd(mEO, mEO, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcpadd(u.vTmp, u.vTmp, 1, 1, 1, 8);
            set_vector_mask(0ULL, (1ULL << (p.mcN * 2u)) - 1ULL);
            vcpadd(mEO, mEO, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcpadd(u.vTmp, u.vTmp, 1, 1, 1, 8);
        } else {
            set_vector_mask(0ULL, (1ULL << (p.mcN * 8u)) - 1ULL);
            vcgadd(mEO, mEO, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcgadd(u.vTmp, u.vTmp, 1, 1, 1, 8);
        }
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputeC2Stats(
        const PackedBufs& u, __ubuf__ float* mEO, __ubuf__ float* sEO,
        __gm__ float* mG, __gm__ float* sG, const PackedParams& p, float eps)
    {
        const uint64_t mcMask = (1ULL << p.mcN) - 1ULL;
        float invL = PipeUtil::SafeRcpU32(p.L);
        set_vector_mask(0ULL, mcMask);
        vmuls(mEO, mEO, invL, 1, 1, 1, 8, 8);
        vmuls(u.vTmp, u.vTmp, invL, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.mBuf), u.gTab, reinterpret_cast<uintptr_t>(mEO), 8, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        vmul(u.nBuf, mEO, mEO, 1, 1, 1, 1, 8, 8, 8);
        vsub(u.yBuf, u.cZero, mEO, 1, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), mEO, mEO, 1, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, u.mBuf, p.mcN);
        pipe_barrier(PIPE_V);

        vsub(u.vTmp, u.vTmp, u.nBuf, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(u.vTmp, u.vTmp, u.cZero, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmuls(u.wBuf, u.vTmp, 3072.0f, 1, 1, 1, 8, 8);
        vsqrt(sEO, u.vTmp, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vcmpv_ge(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask + 4u), u.wBuf, u.nBuf, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.sBuf), u.gTab, reinterpret_cast<uintptr_t>(sEO), 8, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        PipeUtil::StoreStdAndComputeInv(sG, u.sBuf, sEO, u.vTmp, u.iBuf, u.cOne, u.cZero, u.fMask + 8u, p.mcN, eps);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunC2(
        const PackedBufs& u, __ubuf__ float* mEO, __ubuf__ float* sEO,
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        const PackedParams& p, float eps)
    {
        const uint8_t bRep = static_cast<uint8_t>(p.B);
        const uint64_t mcMask = (1ULL << p.mcN) - 1ULL;
        const uint64_t bcMask = (p.B >= 8u) ? ~0ULL : ((1ULL << (p.B * 8u)) - 1ULL);

        __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(u.gTab);
        __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(u.pTab);
        for (uint32_t b = 0u; b < p.B; ++b) {
            const uint64_t pair = static_cast<uint64_t>(b * 4u) | (static_cast<uint64_t>((p.B + b) * 4u) << 32);
            g64[b] = pair;
            p64[b * 4u + 0u] = pair;
            p64[b * 4u + 1u] = pair;
            p64[b * 4u + 2u] = pair;
            p64[b * 4u + 3u] = pair;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);

        ReduceC2Means(u, mEO, p);
        ComputeC2Stats(u, mEO, sEO, mG, sG, p, eps);

        vmul(u.yBuf, u.yBuf, u.iBuf, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, bcMask);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.bcI), u.pTab, reinterpret_cast<uintptr_t>(u.iBuf), 8, 1);
        pipe_barrier(PIPE_V);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.bcM), u.pTab, reinterpret_cast<uintptr_t>(u.yBuf), 8, 1);
        pipe_barrier(PIPE_V);

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (p.L == 32u) {
            vmadd(u.xBuf, u.bcI, u.bcM, bRep, 1, 0, 0, 8, 1, 1);
        } else {
            for (uint32_t b = 0u; b < p.B; ++b) {
                vmadd(u.xBuf + b * 128u, u.bcI + b * 8u, u.bcM + b * 8u, 2, 1, 0, 0, 8, 0, 0);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        PipeUtil::StoreF32(yG, u.xBuf, p.tot);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
        if (__builtin_expect(((u.fMask[0] & u.fMask[4]) & mcMask) != mcMask, 0)) {
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
            RunScalarFallback(xG, yG, mG, sG, p.B, p.L, p.C, eps);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void InitCompactOutTable(
        __ubuf__ uint32_t* pTab, const PackedParams& p)
    {
        if (p.C == 2u && p.L == 8u && p.stride == 8u) {
            __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(pTab);
            uint64_t b0 = 0ULL;
            for (uint32_t b = 0u; b < p.B; ++b) {
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint64_t v0 = b0 + static_cast<uint64_t>(t * 4u);
                    p64[b * 8u + t] = v0 | ((v0 + 32ULL) << 32);
                }
                b0 += 64ULL;
            }
            return;
        }
        if (p.C == 3u && p.L == 7u && p.stride == 8u) {
            __ubuf__ uint32_t* pOut = pTab;
            uint32_t b0 = 0u;
            for (uint32_t b = 0u; b < p.B; ++b) {
                #pragma unroll
                for (uint32_t t = 0u; t < 7u; ++t) {
                    const uint32_t v0 = b0 + t * 4u;
                    pOut[t * 3u + 0u] = v0;
                    pOut[t * 3u + 1u] = v0 + 32u;
                    pOut[t * 3u + 2u] = v0 + 64u;
                }
                pOut += 21u;
                b0 += 96u;
            }
            return;
        }
        PackedOps::BuildGenericOutTable(pTab, p);
    }

    static __aicore__ __attribute__((always_inline)) inline void RunPacked(
        const PackedBufs& u, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        const PackedParams& p, float eps)
    {
        const uint32_t padByte = 508u * 4u;
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(u.gTab), static_cast<int32_t>(padByte), p.pkRep, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(u.pTab), 0, p.totR, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        __ubuf__ uint32_t* seedRow = u.pTab + 192u;
        for (uint32_t t = 0u; t < p.L; ++t) {
            seedRow[t] = t * p.C * 4u;
        }
        InitCompactOutTable(u.pTab, p);
        u.xBuf[508u] = PipeUtil::QuietNaN();
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        PackedOps::BuildGatherTable(u.gTab, seedRow, p);
        pipe_barrier(PIPE_V);

        PackedOps::GatherAndComputeMean(u, p, mG);
        PackedOps::CenterAndComputeVar(u, p);

        PipeUtil::MaskLanes(p.mcN);
        vdiv(u.vTmp, u.vTmp, u.nBuf, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsqrt(u.sBuf, u.vTmp, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_V);
        PipeUtil::StoreStdAndComputeInv(sG, u.sBuf, u.sBuf, u.vTmp, u.iBuf, u.cOne, u.cZero, u.fMask, p.mcN, eps);

        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcI),
              reinterpret_cast<__ubuf__ uint32_t*>(u.iBuf), 1, 8, p.bcRep);
        pipe_barrier(PIPE_V);

        if (p.stride == 8u) {
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vmul(u.eoBuf, u.eoBuf, u.bcI, p.pkRep, 1, 1, 1, 8, 8, 8);
        } else {
            set_vector_mask(0ULL, 0xFFFFULL);
            vmul(u.eoBuf, u.eoBuf, u.bcI, static_cast<uint8_t>(p.mcN), 1, 1, 0, 2, 2, 1);
        }
        pipe_barrier(PIPE_V);
        PackedOps::ScatterAndStoreY(u, p, yG);
    }

public:
    __aicore__ __attribute__((always_inline)) inline void Run(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const PackedParams p = PackedOps::MakeParams(B, L, C);
        const bool isC2 = (C == 2u && p.tot <= 256u && B <= 4u && (L == 32u || L == 64u));
        const bool isPk = (!isC2 && p.mcN <= 16u && L <= 16u && C <= 4u);
        if (__builtin_expect(!isC2 && !isPk, 0)) {
            RunScalarFallback(xG, yG, mG, sG, B, L, C, eps);
            return;
        }

        UbArena ub;
        PackedBufs u;
        PackedOps::AllocBaseBufs(ub, u);
        __ubuf__ float* mEO = ub.AllocTight<float>(64u);
        __ubuf__ float* sEO = ub.AllocTight<float>(64u);

        PipeUtil::LoadF32(u.xBuf, xG, p.tot);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);

        if (isC2) {
            RunC2(u, mEO, sEO, xG, yG, mG, sG, p, eps);
            return;
        }
        RunPacked(u, yG, mG, sG, p, eps);
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_COMPACT_H_
