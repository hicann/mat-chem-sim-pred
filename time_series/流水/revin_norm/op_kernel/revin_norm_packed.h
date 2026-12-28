/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_PACKED_H_
#define REVIN_NORM_PACKED_H_

#include "revin_norm_common.h"

namespace {
namespace revin_ls_v24 {

struct PackedParams {
    uint32_t B;
    uint32_t L;
    uint32_t C;
    uint32_t bLen;
    uint32_t tot;
    uint32_t mcN;
    uint32_t stride;
    uint8_t  totR;
    uint8_t  pkRep;
    uint8_t  bcRep;
};

struct PackedBufs {
    __ubuf__ float*    xBuf;
    __ubuf__ float*    yBuf;
    __ubuf__ float*    eoBuf;
    __ubuf__ float*    cBuf;
    __ubuf__ float*    wBuf;
    __ubuf__ float*    bcM;
    __ubuf__ float*    bcI;
    __ubuf__ float*    cZero;
    __ubuf__ float*    cOne;
    __ubuf__ float*    mBuf;
    __ubuf__ float*    sBuf;
    __ubuf__ float*    nBuf;
    __ubuf__ float*    vTmp;
    __ubuf__ float*    iBuf;
    __ubuf__ uint32_t* gTab;
    __ubuf__ uint32_t* pTab;
    __ubuf__ uint64_t* fMask;
};

struct PackedOps {
    static __aicore__ __attribute__((always_inline)) inline void AllocBaseBufs(UbArena& ub, PackedBufs& u)
    {
        u.xBuf = ub.Alloc<float>(512u);
        u.yBuf = ub.Alloc<float>(512u);
        u.eoBuf = ub.Alloc<float>(512u);
        u.cBuf = ub.Alloc<float>(512u);
        u.wBuf = ub.Alloc<float>(512u);
        u.bcM = ub.Alloc<float>(256u);
        u.bcI = ub.Alloc<float>(256u);
        u.cZero = ub.AllocTight<float>(64u);
        u.cOne = ub.AllocTight<float>(64u);
        u.mBuf = ub.AllocTight<float>(64u);
        u.sBuf = ub.AllocTight<float>(64u);
        u.nBuf = ub.AllocTight<float>(64u);
        u.vTmp = ub.AllocTight<float>(64u);
        u.iBuf = ub.AllocTight<float>(64u);
        u.gTab = ub.Alloc<uint32_t>(256u);
        u.pTab = ub.Alloc<uint32_t>(256u);
        u.fMask = ub.AllocTight<uint64_t>(16u);
    }

    static __aicore__ __attribute__((always_inline)) inline PackedParams MakeParams(
        uint32_t B, uint32_t L, uint32_t C)
    {
        PackedParams p;
        p.B = B;
        p.L = L;
        p.C = C;
        p.bLen = L * C;
        p.tot = B * p.bLen;
        p.mcN = B * C;
        p.stride = (L <= 8u) ? 8u : 16u;
        p.totR = static_cast<uint8_t>((p.tot + 63u) >> 6);
        p.pkRep = static_cast<uint8_t>((p.mcN * p.stride + 63u) >> 6);
        p.bcRep = static_cast<uint8_t>((p.mcN + 7u) >> 3);
        return p;
    }

    static __aicore__ __attribute__((always_inline)) inline void BuildGenericOutTable(
        __ubuf__ uint32_t* pTab, const PackedParams& p)
    {
        __ubuf__ uint32_t* pOut = pTab;
        uint32_t bShift = 0u;
        const uint32_t cStep = p.stride * 4u;
        const uint32_t bStep = p.C * cStep;
        for (uint32_t b = 0u; b < p.B; ++b) {
            uint32_t tOff = bShift;
            for (uint32_t t = 0u; t < p.L; ++t) {
                uint32_t cOff = tOff;
                for (uint32_t c = 0u; c < p.C; ++c) {
                    *pOut++ = cOff;
                    cOff += cStep;
                }
                tOff += 4u;
            }
            bShift += bStep;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void BuildGatherTable(
        __ubuf__ uint32_t* gTab, __ubuf__ uint32_t* seedRow, const PackedParams& p)
    {
        PipeUtil::MaskLanes(p.L);
        __ubuf__ int32_t* gi = reinterpret_cast<__ubuf__ int32_t*>(gTab);
        __ubuf__ int32_t* si = reinterpret_cast<__ubuf__ int32_t*>(seedRow);
        if (p.C == 3u) {
            for (uint32_t b = 0u; b < p.B; ++b) {
                const int32_t baseD = static_cast<int32_t>(b * p.bLen * 4u);
                __ubuf__ int32_t* gb = gi + b * 3u * p.stride;
                vadds(gb, si, baseD, 1, 1, 1, 8, 8);
                vadds(gb + p.stride, si, baseD + 4, 1, 1, 1, 8, 8);
                vadds(gb + 2u * p.stride, si, baseD + 8, 1, 1, 1, 8, 8);
            }
            return;
        }
        for (uint32_t b = 0u; b < p.B; ++b) {
            for (uint32_t c = 0u; c < p.C; ++c) {
                const int32_t delta = static_cast<int32_t>((b * p.bLen + c) * 4u);
                vadds(gi + (b * p.C + c) * p.stride, si, delta, 1, 1, 1, 8, 8);
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void GatherAndComputeMean(
        const PackedBufs& u, const PackedParams& p, __gm__ float* mG)
    {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.eoBuf), u.gTab, reinterpret_cast<uintptr_t>(u.xBuf), 8, p.pkRep);
        pipe_barrier(PIPE_V);

        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), u.eoBuf, u.eoBuf, p.pkRep, 1, 1, 1, 8, 8, 8);
        set_cmpmask(u.cZero);
        pipe_barrier(PIPE_V);
        vsel(u.cBuf, u.eoBuf, reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), p.pkRep, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.wBuf, u.cOne, reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), p.pkRep, 1, 1, 1, 8, 0, 8, 1);
        pipe_barrier(PIPE_V);

        vcgadd(u.mBuf, u.cBuf, p.pkRep, 1, 1, 8);
        vcgadd(u.nBuf, u.wBuf, p.pkRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        if (p.stride == 16u) {
            PipeUtil::MaskLanes(p.mcN * 2u);
            vcpadd(u.mBuf, u.mBuf, 1, 1, 1, 8);
            vcpadd(u.nBuf, u.nBuf, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
        }

        PipeUtil::MaskLanes(p.mcN);
        vdiv(u.mBuf, u.mBuf, u.nBuf, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcM),
              reinterpret_cast<__ubuf__ uint32_t*>(u.mBuf), 1, 8, p.bcRep);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        PipeUtil::StoreF32(mG, u.mBuf, p.mcN);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void CenterAndComputeVar(
        const PackedBufs& u, const PackedParams& p)
    {
        if (p.stride == 8u) {
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vsub(u.eoBuf, u.eoBuf, u.bcM, p.pkRep, 1, 1, 1, 8, 8, 8);
        } else {
            set_vector_mask(0ULL, 0xFFFFULL);
            vsub(u.eoBuf, u.eoBuf, u.bcM, static_cast<uint8_t>(p.mcN), 1, 1, 0, 2, 2, 1);
        }
        pipe_barrier(PIPE_V);

        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vsel(u.cBuf, u.eoBuf, reinterpret_cast<__ubuf__ uint8_t*>(u.fMask), p.pkRep, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vmul(u.cBuf, u.cBuf, u.cBuf, p.pkRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vcgadd(u.vTmp, u.cBuf, p.pkRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        if (p.stride == 16u) {
            PipeUtil::MaskLanes(p.mcN * 2u);
            vcpadd(u.vTmp, u.vTmp, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ScatterAndStoreY(
        const PackedBufs& u, const PackedParams& p, __gm__ float* yG)
    {
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.yBuf), u.pTab, reinterpret_cast<uintptr_t>(u.eoBuf), 8, p.totR);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        PipeUtil::StoreF32(yG, u.yBuf, p.tot);
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_PACKED_H_
