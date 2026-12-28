/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_PIPE512_H_
#define REVIN_NORM_PIPE512_H_

#include "revin_norm_common.h"

namespace {
namespace revin_ls_v24 {

// ============================================================================
// Die-Batch Sub-Engine 2: BatchPipe512Op (C10: 4-Slot Staggered vmadd Ring!)
// ============================================================================
class BatchPipe512Op {
    struct Pipe512Ub {
        __ubuf__ float*    buf0;
        __ubuf__ float*    buf1;
        __ubuf__ float*    buf2;
        __ubuf__ float*    buf3;
        __ubuf__ float*    sqBuf;
        __ubuf__ float*    r1A;
        __ubuf__ float*    r1B;
        __ubuf__ float*    r2A;
        __ubuf__ float*    r2B;
        __ubuf__ float*    mOut;
        __ubuf__ float*    sOut;
        __ubuf__ float*    sumX;
        __ubuf__ float*    sumQ;
        __ubuf__ float*    m2;
        __ubuf__ float*    negM;
        __ubuf__ float*    var16;
        __ubuf__ float*    chk16;
        __ubuf__ float*    inv16;
        __ubuf__ float*    bias16;
        __ubuf__ float*    tmp16;
        __ubuf__ float*    cZero;
        __ubuf__ float*    cOne;
        __ubuf__ float*    bcI;
        __ubuf__ float*    bcB;
        __ubuf__ uint64_t* fMask;
        __ubuf__ uint64_t* sMask;

        __aicore__ __attribute__((always_inline)) inline Pipe512Ub()
        {
            UbArena ub;
            buf0   = ub.Alloc<float>(8192u);
            buf1   = ub.Alloc<float>(8192u);
            buf2   = ub.Alloc<float>(8192u);
            buf3   = ub.Alloc<float>(8192u);
            sqBuf  = ub.Alloc<float>(8192u);
            r1A    = ub.Alloc<float>(1024u);
            r1B    = ub.Alloc<float>(1024u);
            r2A    = ub.AllocTight<float>(128u);
            r2B    = ub.AllocTight<float>(128u);
            mOut   = ub.AllocTight<float>(320u);
            sOut   = ub.AllocTight<float>(320u);
            sumX   = ub.AllocTight<float>(64u);
            sumQ   = ub.AllocTight<float>(64u);
            m2     = ub.AllocTight<float>(64u);
            negM   = ub.AllocTight<float>(64u);
            var16  = ub.AllocTight<float>(64u);
            chk16  = ub.AllocTight<float>(64u);
            inv16  = ub.AllocTight<float>(64u);
            bias16 = ub.AllocTight<float>(64u);
            tmp16  = ub.AllocTight<float>(64u);
            cZero  = ub.AllocTight<float>(64u);
            cOne   = ub.AllocTight<float>(64u);
            bcI    = ub.AllocTight<float>(128u);
            bcB    = ub.AllocTight<float>(128u);
            fMask  = ub.AllocTight<uint64_t>(64u);
            sMask  = ub.AllocTight<uint64_t>(64u);
        }
    };

    static __aicore__ __attribute__((always_inline)) inline __ubuf__ float* RingBuf(
        const Pipe512Ub& u, uint32_t slot)
    {
        if (slot == 0u) {
            return u.buf0;
        }
        if (slot == 1u) {
            return u.buf1;
        }
        return (slot == 2u) ? u.buf2 : u.buf3;
    }

    static __aicore__ __attribute__((always_inline)) inline void RepairSingleRowMean(
        const Pipe512Ub& u, __ubuf__ uint8_t* rMask)
    {
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vcmpv_eq(rMask, u.buf0, u.buf0, 8, 1, 1, 1, 8, 8, 8);
        set_cmpmask(u.cZero);
        pipe_barrier(PIPE_V);
        vsel(u.buf1, u.buf0, rMask, 8, 1, 1, 1, 8, 8, 8, 1);
        vsel(u.sqBuf, u.cOne, rMask, 8, 1, 1, 1, 8, 0, 8, 1);
        pipe_barrier(PIPE_V);

        vcgadd(u.r1A, u.buf1, 8, 1, 1, 8);
        vcgadd(u.r1B, u.sqBuf, 8, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgadd(u.r2A, u.r1A, 1, 1, 1, 8);
        vcgadd(u.r2B, u.r1B, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFULL);
        vcgadd(u.sumX, u.r2A, 1, 1, 1, 8);
        vcgadd(u.sumQ, u.r2B, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 1ULL);
        vdiv(u.tmp16, u.sumX, u.sumQ, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcI),
              reinterpret_cast<__ubuf__ uint32_t*>(u.tmp16), 1, 8, 1);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void RepairSingleRowNorm(
        const Pipe512Ub& u, __ubuf__ uint8_t* rMask, __gm__ float* yG,
        uint32_t gRow, uint32_t r, float eps)
    {
        vsub(u.buf1, u.buf0, u.bcI, 8, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vsel(u.sqBuf, u.buf1, rMask, 8, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vmul(u.sqBuf, u.sqBuf, u.sqBuf, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcgadd(u.r1B, u.sqBuf, 8, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgadd(u.r2B, u.r1B, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFULL);
        vcgadd(u.inv16, u.r2B, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 1ULL);
        vdiv(u.inv16, u.inv16, u.sumQ, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsqrt(u.sumX, u.inv16, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(u.inv16, u.sumX, eps, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(u.inv16, u.cOne, u.inv16, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcI),
              reinterpret_cast<__ubuf__ uint32_t*>(u.inv16), 1, 8, 1);
        pipe_barrier(PIPE_V);
        vmul(u.buf1, u.buf1, u.bcI, 8, 1, 1, 0, 8, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        u.mOut[r] = u.tmp16[0];
        u.sOut[r] = u.sumX[0];
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        copy_ubuf_to_gm(yG + static_cast<uint64_t>(gRow) * 512u, u.buf1, 0, 1, 64, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    }

    static __aicore__ __attribute__((cold, noinline)) void RepairNanRowsVec(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t bStart, uint32_t bCnt, float eps)
    {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        Pipe512Ub u;
        __ubuf__ uint8_t* rMask = reinterpret_cast<__ubuf__ uint8_t*>(u.bcB);
        for (uint32_t r = 0u; r < bCnt; ++r) {
            const uint32_t ci = r >> 4;
            const uint32_t bit = r & 15u;
            const uint64_t ok = u.fMask[ci * 4u] & u.sMask[ci * 4u];
            if (((ok >> bit) & 1ULL) != 0ULL) {
                continue;
            }
            const uint32_t gRow = bStart + r;
            copy_gm_to_ubuf(
                u.buf0, const_cast<__gm__ float*>(xG + static_cast<uint64_t>(gRow) * 512u), 0, 1, 64, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            RepairSingleRowMean(u, rMask);
            RepairSingleRowNorm(u, rMask, yG, gRow, r, eps);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        copy_ubuf_to_gm(mG + bStart, u.mOut, 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);
        copy_ubuf_to_gm(sG + bStart, u.sOut, 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);
    }

    static __aicore__ __attribute__((always_inline)) inline void PrimeRingBuffers(
        const Pipe512Ub& u, __gm__ const float* xPtr, uint32_t cCnt)
    {
        copy_gm_to_ubuf(u.buf0, const_cast<__gm__ float*>(xPtr), 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (cCnt > 1u) {
            copy_gm_to_ubuf(u.buf1, const_cast<__gm__ float*>(xPtr + 8192u), 0, 1, 1024, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        if (cCnt > 2u) {
            copy_gm_to_ubuf(u.buf2, const_cast<__gm__ float*>(xPtr + 16384u), 0, 1, 1024, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        if (cCnt > 3u) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        }
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vector_dup(u.cZero, 0.0f, 1, 1, 1, 8, 8);
        vector_dup(u.cOne, 1.0f, 1, 1, 1, 8, 8);
    }

    static __aicore__ __attribute__((always_inline)) inline void ReduceChunk512(
        const Pipe512Ub& u, __ubuf__ float* cur, __ubuf__ float* cm, __ubuf__ float* cs, uint32_t ci)
    {
        float inv512 = 1.0f / 512.0f;
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vmul(u.sqBuf, cur, cur, 128, 1, 1, 1, 8, 8, 8);
        vcgadd(u.r1A, cur, 128, 1, 1, 8);
        pipe_barrier(PIPE_V);

        vcgadd(u.r1B, u.sqBuf, 128, 1, 1, 8);
        vcgadd(u.r2A, u.r1A, 16, 1, 1, 8);
        pipe_barrier(PIPE_V);

        vcgadd(u.r2B, u.r1B, 16, 1, 1, 8);
        vcgadd(u.sumX, u.r2A, 2, 1, 1, 8);
        pipe_barrier(PIPE_V);

        vcgadd(u.sumQ, u.r2B, 2, 1, 1, 8);
        set_vector_mask(0ULL, 0xFFFFULL);
        vmuls(cm, u.sumX, inv512, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vmuls(u.tmp16, u.sumQ, inv512, 1, 1, 1, 8, 8);
        vmul(u.m2, cm, cm, 1, 1, 1, 1, 8, 8, 8);
        vsub(u.negM, u.cZero, cm, 1, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(u.fMask + ci * 4u), cm, cm, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vsub(u.var16, u.tmp16, u.m2, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(u.var16, u.var16, u.cZero, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmuls(u.chk16, u.var16, 4096.0f, 1, 1, 1, 8, 8);
        vsqrt(cs, u.var16, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    static __aicore__ __attribute__((always_inline)) inline void NormAndStoreChunk512(
        const Pipe512Ub& u, __ubuf__ float* cur, __ubuf__ float* cs, __gm__ float* yPtr,
        uint32_t ci, uint32_t cCnt, event_t ev, float eps)
    {
        vcmpv_ge(reinterpret_cast<__ubuf__ uint8_t*>(u.sMask + ci * 4u), u.chk16, u.m2, 1, 1, 1, 1, 8, 8, 8);
        vadds(u.tmp16, cs, eps, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vdiv(u.inv16, u.cOne, u.tmp16, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(u.bias16, u.negM, u.inv16, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcI),
              reinterpret_cast<__ubuf__ uint32_t*>(u.inv16), 1, 8, 2);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.bcB),
              reinterpret_cast<__ubuf__ uint32_t*>(u.bias16), 1, 8, 2);
        pipe_barrier(PIPE_V);

        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            vmadd(cur + r * 512u, u.bcI + r * 8u, u.bcB + r * 8u, 8, 1, 0, 0, 8, 0, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(yPtr, cur, 0, 1, 1024, 0, 0);
        if (ci + 4u < cCnt) {
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void FinalizeAndRepair512(
        const Pipe512Ub& u, __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t bStart, uint32_t bCnt, uint32_t cCnt, float eps)
    {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        copy_ubuf_to_gm(mG + bStart, u.mOut, 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);
        copy_ubuf_to_gm(sG + bStart, u.sOut, 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
        uint64_t okAll = 0xFFFFULL;
        for (uint32_t ci = 0u; ci < cCnt; ++ci) {
            okAll &= (u.fMask[ci * 4u] & u.sMask[ci * 4u]);
        }
        if (__builtin_expect((okAll & 0xFFFFULL) != 0xFFFFULL, 0)) {
            RepairNanRowsVec(xG, yG, mG, sG, bStart, bCnt, eps);
        }
    }

public:
    __aicore__ __attribute__((always_inline)) inline void Run(
        __gm__ const float* xG, __gm__ float* yG, __gm__ float* mG, __gm__ float* sG,
        uint32_t baseC, uint32_t remC, float eps)
    {
        const uint32_t wid = static_cast<uint32_t>(get_block_idx());
        const uint32_t cStart = wid * baseC + ((wid < remC) ? wid : remC);
        const uint32_t cCnt = baseC + ((wid < remC) ? 1u : 0u);
        if (cCnt == 0u || (cCnt << 4) > 256u) {
            return;
        }

        const uint32_t bStart = cStart << 4;
        const uint32_t bCnt = cCnt << 4;
        Pipe512Ub u;
        __gm__ const float* xPtr = xG + static_cast<uint64_t>(bStart) * 512u;
        __gm__ float* yPtr = yG + static_cast<uint64_t>(bStart) * 512u;
        PrimeRingBuffers(u, xPtr, cCnt);
        __gm__ const float* xPref = xPtr + 24576u;

        #pragma nounroll
        for (uint32_t ci = 0u; ci < cCnt; ++ci) {
            const uint32_t slot = ci & 3u;
            const uint32_t prev = (ci + 3u) & 3u;
            const event_t ev = static_cast<event_t>(slot);
            const event_t pEv = static_cast<event_t>(prev);
            if (ci + 3u < cCnt) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, pEv);
                copy_gm_to_ubuf(RingBuf(u, prev), const_cast<__gm__ float*>(xPref), 0, 1, 1024, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, pEv);
                xPref += 8192u;
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            __ubuf__ float* cur = RingBuf(u, slot);
            ReduceChunk512(u, cur, u.mOut + ci * 16u, u.sOut + ci * 16u, ci);
            NormAndStoreChunk512(u, cur, u.sOut + ci * 16u, yPtr, ci, cCnt, ev, eps);
            yPtr += 8192u;
        }
        FinalizeAndRepair512(u, xG, yG, mG, sG, bStart, bCnt, cCnt, eps);
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_PIPE512_H_
