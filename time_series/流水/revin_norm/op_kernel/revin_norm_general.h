/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_GENERAL_H_
#define REVIN_NORM_GENERAL_H_

#include "revin_norm_packed.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Affine & Universal Fallback Engine (C07 vmadd fast path + arbitrary shapes)
// ============================================================================
class AffineAndGeneralOp {
    struct AffExtBufs {
        __ubuf__ float*    bcB;
        __ubuf__ float*    gBuf;
        __ubuf__ float*    bBuf;
        __ubuf__ float*    gExp;
        __ubuf__ float*    bExp;
        __ubuf__ uint32_t* aTab;

        __aicore__ __attribute__((always_inline)) inline explicit AffExtBufs(UbArena& ub)
        {
            bcB = ub.Alloc<float>(256u);
            gBuf = ub.AllocTight<float>(64u);
            bBuf = ub.AllocTight<float>(64u);
            gExp = ub.AllocTight<float>(64u);
            bExp = ub.AllocTight<float>(64u);
            aTab = ub.AllocTight<uint32_t>(64u);
        }
    };

    struct GenUb {
        __ubuf__ float* xBuf;
        __ubuf__ float* yBuf;
        __ubuf__ float* mBuf;
        __ubuf__ float* sBuf;
        __ubuf__ float* iBuf;
        __ubuf__ float* gBuf;
        __ubuf__ float* bBuf;
        __ubuf__ float* sumB;
        __ubuf__ float* cntB;
        __ubuf__ float* sqB;

        __aicore__ __attribute__((always_inline)) inline GenUb()
        {
            UbArena ub;
            xBuf = ub.AllocTight<float>(64u);
            yBuf = ub.AllocTight<float>(64u);
            mBuf = ub.AllocTight<float>(64u);
            sBuf = ub.AllocTight<float>(64u);
            iBuf = ub.AllocTight<float>(64u);
            gBuf = ub.AllocTight<float>(64u);
            bBuf = ub.AllocTight<float>(64u);
            sumB = ub.AllocTight<float>(64u);
            cntB = ub.AllocTight<float>(64u);
            sqB  = ub.AllocTight<float>(64u);
        }
    };

    static __aicore__ __attribute__((always_inline)) inline void InitAffOutTable(
        __ubuf__ uint32_t* pTab, __ubuf__ uint32_t* aTab, const PackedParams& p)
    {
        for (uint32_t b = 0u; b < p.B; ++b) {
            for (uint32_t c = 0u; c < p.C; ++c) {
                aTab[b * p.C + c] = c * 4u;
            }
        }
        if (p.C == 3u && p.L == 16u && p.stride == 16u) {
            __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(pTab);
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; t += 2u) {
                const uint64_t a = static_cast<uint64_t>(t * 4u);
                p64[3u * (t >> 1) + 0u] = a | ((64ULL + a) << 32);
                p64[3u * (t >> 1) + 1u] = (128ULL + a) | ((a + 4ULL) << 32);
                p64[3u * (t >> 1) + 2u] = (68ULL + a) | ((132ULL + a) << 32);
            }
            return;
        }
        PackedOps::BuildGenericOutTable(pTab, p);
    }

    static __aicore__ __attribute__((always_inline)) inline void ApplyAffScaleAndNorm(
        const PackedBufs& u, const AffExtBufs& e, __gm__ float* sG, const PackedParams& p, float eps)
    {
        PipeUtil::MaskLanes(p.mcN);
        vdiv(u.vTmp, u.vTmp, u.nBuf, 1, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(e.gExp), e.aTab, reinterpret_cast<uintptr_t>(e.gBuf), 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(e.bExp), e.aTab, reinterpret_cast<uintptr_t>(e.bBuf), 8, 1);
        pipe_barrier(PIPE_V);
        vsqrt(u.sBuf, u.vTmp, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(e.bcB),
              reinterpret_cast<__ubuf__ uint32_t*>(e.bExp), 1, 8, p.bcRep);
        pipe_barrier(PIPE_V);

        PipeUtil::StoreStdAndComputeInv(sG, u.sBuf, u.sBuf, u.vTmp, u.iBuf, u.cOne, u.cZero, u.fMask, p.mcN, eps);
        vmul(u.iBuf, u.iBuf, e.gExp, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcI),
              reinterpret_cast<__ubuf__ uint32_t*>(u.iBuf), 1, 8, p.bcRep);
        pipe_barrier(PIPE_V);

        if (p.stride == 8u) {
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vmadd(u.eoBuf, u.bcI, e.bcB, p.pkRep, 1, 1, 1, 8, 8, 8);
        } else {
            set_vector_mask(0ULL, 0xFFFFULL);
            vmadd(u.eoBuf, u.bcI, e.bcB, static_cast<uint8_t>(p.mcN), 1, 0, 0, 2, 1, 1);
        }
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputeGenTileMeanVar(
        const GenUb& u, __gm__ const float* xG, uint64_t bOff,
        uint32_t L, uint32_t C, uint32_t c0, uint32_t nc)
    {
        const float qnan = PipeUtil::QuietNaN();
        for (uint32_t i = 0u; i < nc; ++i) {
            u.sumB[i] = 0.0f;
            u.cntB[i] = 0.0f;
            u.sqB[i] = 0.0f;
        }
        for (uint32_t t = 0u; t < L; ++t) {
            PipeUtil::LoadF32(u.xBuf, xG + bOff + static_cast<uint64_t>(t) * C + c0, nc);
            pipe_barrier(PIPE_ALL);
            for (uint32_t i = 0u; i < nc; ++i) {
                const float v = u.xBuf[i];
                if (v == v) {
                    u.sumB[i] += v;
                    u.cntB[i] += 1.0f;
                }
            }
        }
        for (uint32_t i = 0u; i < nc; ++i) {
            const float cnt = u.cntB[i];
            if (cnt == 0.0f || cnt < 0.0f) {
                u.mBuf[i] = qnan;
            } else {
                u.mBuf[i] = u.sumB[i] / cnt;
            }
        }
        for (uint32_t t = 0u; t < L; ++t) {
            PipeUtil::LoadF32(u.xBuf, xG + bOff + static_cast<uint64_t>(t) * C + c0, nc);
            pipe_barrier(PIPE_ALL);
            for (uint32_t i = 0u; i < nc; ++i) {
                const float v = u.xBuf[i];
                if (v == v) {
                    const float dv = v - u.mBuf[i];
                    u.sqB[i] += dv * dv;
                }
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void StoreGenTileOutputs(
        const GenUb& u, __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint64_t bOff, uint32_t b, uint32_t L, uint32_t C, uint32_t c0, uint32_t nc, uint32_t aff, float eps)
    {
        const float qnan = PipeUtil::QuietNaN();
        for (uint32_t i = 0u; i < nc; ++i) {
            const float cnt = u.cntB[i];
            if (cnt == 0.0f || cnt < 0.0f) {
                u.sBuf[i] = qnan;
                u.iBuf[i] = qnan;
            } else {
                const float sd = PipeUtil::FastSqrt(PipeUtil::SafeDivF32(u.sqB[i], cnt));
                const float iv = PipeUtil::SafeRcpF32(sd + eps);
                u.sBuf[i] = sd;
                u.iBuf[i] = (aff != 0u) ? (iv * u.gBuf[i]) : iv;
            }
        }
        pipe_barrier(PIPE_ALL);
        PipeUtil::StoreF32(mG + static_cast<uint64_t>(b) * C + c0, u.mBuf, nc);
        PipeUtil::StoreF32(sG + static_cast<uint64_t>(b) * C + c0, u.sBuf, nc);
        pipe_barrier(PIPE_ALL);

        for (uint32_t t = 0u; t < L; ++t) {
            PipeUtil::LoadF32(u.xBuf, xG + bOff + static_cast<uint64_t>(t) * C + c0, nc);
            pipe_barrier(PIPE_ALL);
            for (uint32_t i = 0u; i < nc; ++i) {
                const float v = u.xBuf[i];
                const float bias = (aff != 0u) ? u.bBuf[i] : 0.0f;
                u.yBuf[i] = (v == v) ? ((v - u.mBuf[i]) * u.iBuf[i] + bias) : qnan;
            }
            pipe_barrier(PIPE_ALL);
            PipeUtil::StoreF32(yG + bOff + static_cast<uint64_t>(t) * C + c0, u.yBuf, nc);
            pipe_barrier(PIPE_ALL);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void PrepareAffTables(
        const PackedBufs& u, const AffExtBufs& e, const PackedParams& p)
    {
        const uint32_t padByte = 508u * 4u;
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(u.gTab), static_cast<int32_t>(padByte), p.pkRep, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(u.pTab), 0, p.totR, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        __ubuf__ uint32_t* seedRow = u.pTab + 192u;
        for (uint32_t t = 0u; t < p.L; ++t) {
            seedRow[t] = t * p.C * 4u;
        }
        InitAffOutTable(u.pTab, e.aTab, p);
        u.xBuf[508u] = PipeUtil::QuietNaN();
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        PackedOps::BuildGatherTable(u.gTab, seedRow, p);
        if (p.C == 3u && p.L == 16u && p.stride == 16u && p.B > 1u) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            __ubuf__ int32_t* pi = reinterpret_cast<__ubuf__ int32_t*>(u.pTab);
            for (uint32_t b = 1u; b < p.B; ++b) {
                vadds(pi + b * 48u, pi, static_cast<int32_t>(b * 192u), 1, 1, 1, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
    }

public:
    __aicore__ __attribute__((always_inline)) inline void RunPackedAff(
        __gm__ const float* xG, __gm__ const float* gG, __gm__ const float* bG,
        __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t B, uint32_t L, uint32_t C, float eps)
    {
        const PackedParams p = PackedOps::MakeParams(B, L, C);
        UbArena ub;
        PackedBufs u;
        PackedOps::AllocBaseBufs(ub, u);
        AffExtBufs e(ub);

        PipeUtil::LoadF32(u.xBuf, xG, p.tot);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        PipeUtil::LoadF32(e.gBuf, gG, C);
        PipeUtil::LoadF32(e.bBuf, bG, C);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        PrepareAffTables(u, e, p);
        PackedOps::GatherAndComputeMean(u, p, mG);
        PackedOps::CenterAndComputeVar(u, p);
        ApplyAffScaleAndNorm(u, e, sG, p, eps);
        PackedOps::ScatterAndStoreY(u, p, yG);
    }

    static __aicore__ __attribute__((cold, noinline)) void RunGeneral(
        __gm__ const float* xG, __gm__ const float* gG, __gm__ const float* bG,
        __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        AffineShapeArgs sh, float eps)
    {
        const uint32_t B = static_cast<uint32_t>(sh.b);
        const uint32_t L = static_cast<uint32_t>(sh.l);
        const uint32_t C = static_cast<uint32_t>(sh.c);
        const uint32_t aff = static_cast<uint32_t>(sh.aff);
        const uint32_t wid = static_cast<uint32_t>(get_block_idx()) * 2u + static_cast<uint32_t>(get_subblockid());
        const uint32_t nW = static_cast<uint32_t>(get_block_num()) * 2u;
        const uint32_t cTiles = (C + 63u) >> 6;
        const uint32_t nJobs = B * cTiles;
        if (wid >= nJobs || cTiles == 0u) {
            return;
        }

        GenUb u;
        for (uint32_t jobId = wid; jobId < nJobs; jobId += nW) {
            const uint32_t b = PipeUtil::SafeDivU32(jobId, cTiles);
            const uint32_t c0 = PipeUtil::SafeModU32(jobId, cTiles) * 64u;
            const uint32_t nc = ((C - c0) < 64u) ? (C - c0) : 64u;
            const uint64_t bOff = static_cast<uint64_t>(b) * L * C;
            if (aff != 0u) {
                PipeUtil::LoadF32(u.gBuf, gG + c0, nc);
                PipeUtil::LoadF32(u.bBuf, bG + c0, nc);
                pipe_barrier(PIPE_ALL);
            }
            ComputeGenTileMeanVar(u, xG, bOff, L, C, c0, nc);
            StoreGenTileOutputs(u, xG, yG, mG, sG, bOff, b, L, C, c0, nc, aff, eps);
        }
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_GENERAL_H_
