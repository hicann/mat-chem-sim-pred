/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_QUAD_H
#define QIJI_BP_KUNIT_QUAD_H

#include "kunit_bp_codec.h"

namespace qiji_bp_dev {

struct BpQuadEngine {
    __aicore__ __attribute__((always_inline)) static int32_t SelectSlot(
        int32_t len, uint64_t edgeW, int32_t& r0, int32_t& r1, int32_t& r2, int32_t& r3)
    {
        if (len <= 0) {
            return -1;
        }
        const int32_t e0 = static_cast<int32_t>(edgeW & 0xFFFFu);
        const int32_t e1 = static_cast<int32_t>((edgeW >> 16) & 0xFFFFu);
        const int32_t e2 = static_cast<int32_t>((edgeW >> 32) & 0xFFFFu);
        const int32_t e3 = static_cast<int32_t>((edgeW >> 48) & 0xFFFFu);
        if (len <= e0) {
            const int32_t slot = r0;
            r0 += len;
            return slot;
        }
        if (len <= e1) {
            const int32_t slot = r1;
            r1 += len;
            return slot;
        }
        if (len <= e2) {
            const int32_t slot = r2;
            r2 += len;
            return slot;
        }
        if (len <= e3) {
            const int32_t slot = r3;
            r3 += len;
            return slot;
        }
        return -1;
    }

    __aicore__ __attribute__((always_inline)) static uint64_t BuildMaskBits(
        int32_t ng, int32_t cap, int32_t n0, int32_t n1, int32_t n2, int32_t n3)
    {
        uint64_t bits = (n0 >= 64) ? ~0ULL : ((1ULL << n0) - 1ULL);
        if (ng > 1 && n1 > 0) {
            const uint64_t m1 = (n1 >= 64) ? ~0ULL : ((1ULL << n1) - 1ULL);
            bits |= (m1 << cap);
        }
        if (ng > 2 && n2 > 0) {
            const uint64_t m2 = (n2 >= 64) ? ~0ULL : ((1ULL << n2) - 1ULL);
            bits |= (m2 << (2 * cap));
        }
        if (ng > 3 && n3 > 0) {
            const uint64_t m3 = (n3 >= 64) ? ~0ULL : ((1ULL << n3) - 1ULL);
            bits |= (m3 << (3 * cap));
        }
        return bits;
    }

#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((always_inline)) static void GatherSpan64(
        __ubuf__ uint32_t* ud, __ubuf__ uint64_t* ut, __ubuf__ uint8_t* us,
        uint32_t se, uint32_t de, uint32_t rm)
    {
        uint32_t ba = de & ~7u;
        const uint32_t ld = de & 7u;
        uint32_t fe = ld + rm;
        if (fe > 64u) {
            fe = 64u;
        }
        set_mask_norm();
        set_vector_mask(0, (~0ULL >> (64u - fe)) & (~0ULL << ld));
        vgather(ud + ba, reinterpret_cast<__ubuf__ uint32_t*>(ut),
                reinterpret_cast<uintptr_t>(us + static_cast<int32_t>(se - ld) * 4), 8, 1);
        const uint32_t done = fe - ld;
        ba += 64u;
        se += done;
        rm -= done;
        if (rm >= 64u) {
            set_mask_norm();
            set_vector_mask(0, ~0ULL);
            do {
                vgather(ud + ba, reinterpret_cast<__ubuf__ uint32_t*>(ut),
                        reinterpret_cast<uintptr_t>(us + se * 4), 8, 1);
                ba += 64u;
                se += 64u;
                rm -= 64u;
            } while (rm >= 64u);
        }
        if (rm > 0u) {
            set_mask_norm();
            set_vector_mask(0, (~0ULL >> (64u - rm)));
            vgather(ud + ba, reinterpret_cast<__ubuf__ uint32_t*>(ut),
                    reinterpret_cast<uintptr_t>(us + se * 4), 8, 1);
        }
    }

    __aicore__ __attribute__((always_inline)) static void RunDataLoop(
        __gm__ const int32_t* __restrict__ offGm,
        __ubuf__ uint32_t* ud, __ubuf__ uint64_t* ut, __ubuf__ uint8_t* us,
        int32_t bsz, int32_t cap, int32_t nc, uint64_t edgeW)
    {
        int32_t prev = offGm[0];
        int32_t r0 = 0;
        int32_t r1 = cap;
        int32_t r2 = 2 * cap;
        int32_t r3 = 3 * cap;
        for (int32_t b = 0; b < bsz; ++b) {
            const int32_t nxt = offGm[b + 1];
            const int32_t len = nxt - prev;
            const int32_t rdst = SelectSlot(len, edgeW, r0, r1, r2, r3);
            if (rdst >= 0) {
                GatherSpan64(ud, ut, us, static_cast<uint32_t>(prev * nc),
                             static_cast<uint32_t>(rdst * nc), static_cast<uint32_t>(len * nc));
            }
            prev = nxt;
        }
    }

    __aicore__ __attribute__((always_inline)) static void RunData(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        uint64_t geomW, uint64_t edgeW)
    {
        const int32_t bsz = static_cast<int32_t>(geomW & 0x3Fu);
        const int32_t cap = static_cast<int32_t>((geomW >> 6) & 0x3Fu);
        const int32_t ng = static_cast<int32_t>((geomW >> 12) & 0x3u) + 1;
        const int32_t nr = static_cast<int32_t>((geomW >> 16) & 0xFFu);
        const int32_t nc = static_cast<int32_t>((geomW >> 24) & 0xFFu);
        uint32_t pad = static_cast<uint32_t>(geomW >> 32);
        const uint32_t inB = static_cast<uint32_t>(nr * nc * 4);
        const uint32_t outB = static_cast<uint32_t>(ng * cap * nc * 4);

        __ubuf__ uint64_t* ut = reinterpret_cast<__ubuf__ uint64_t*>(0);
        __ubuf__ uint8_t* us = reinterpret_cast<__ubuf__ uint8_t*>(512);
        __ubuf__ uint32_t* ud = reinterpret_cast<__ubuf__ uint32_t*>(16896);

        copy_gm_to_ubuf(us, const_cast<__gm__ uint8_t*>(srcGm),
                        0, 1, static_cast<uint16_t>((inB + 31u) >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(ud, pad, static_cast<uint8_t>((outB + 255u) >> 8), 1, 1, 8, 8);
        BpGatherEmitter<false>::BuildTable(ut, 64u);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        RunDataLoop(offGm, ud, ut, us, bsz, cap, nc, edgeW);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ uint32_t*>(dstGm), ud, 0, 1, outB, 0, 0, 0, 0);
    }

    __aicore__ __attribute__((always_inline)) static void RunMeta(
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t geomW, uint64_t edgeW)
    {
        const int32_t bsz = static_cast<int32_t>(geomW & 0x3Fu);
        const int32_t cap = static_cast<int32_t>((geomW >> 6) & 0x3Fu);
        const int32_t ng = static_cast<int32_t>((geomW >> 12) & 0x3u) + 1;
        __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(256);
        __ubuf__ uint64_t* um = reinterpret_cast<__ubuf__ uint64_t*>(512);
        int32_t prev = offGm[0];
        int32_t r0 = 0;
        int32_t r1 = cap;
        int32_t r2 = 2 * cap;
        int32_t r3 = 3 * cap;
        int32_t b = 0;
        do {
            const int32_t nxt = offGm[b + 1];
            ui[b] = SelectSlot(nxt - prev, edgeW, r0, r1, r2, r3);
            prev = nxt;
            ++b;
        } while (b < bsz);
        const int32_t n0 = r0;
        const int32_t n1 = r1 - cap;
        const int32_t n2 = r2 - 2 * cap;
        const int32_t n3 = r3 - 3 * cap;
        uc[0] = n0;
        uc[1] = n1;
        uc[2] = n2;
        uc[3] = n3;
        const uint64_t bits = BuildMaskBits(ng, cap, n0, n1, n2, n3);
        BpMaskCodec::StoreMask64(um, bits);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(mskGm, reinterpret_cast<__ubuf__ uint8_t*>(um),
                                 0, 1, static_cast<uint32_t>(ng * cap), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(invGm, ui, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, static_cast<uint32_t>(ng * 4), 0, 0, 0, 0);
    }
#endif

    __aicore__ __attribute__((always_inline)) static void Run(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t geomW, uint64_t edgeW, int64_t workers)
    {
#ifdef __DAV_C220_VEC__
        const int64_t wid = BpGetWorkerId();
        const int64_t nwk = BpGetWorkerCount(workers);
        if (wid == 0) {
            RunData(srcGm, offGm, dstGm, geomW, edgeW);
            if (nwk == 1) {
                BpSyncAllPipes();
                RunMeta(offGm, mskGm, invGm, capGm, geomW, edgeW);
            }
        } else if (wid == 1) {
            RunMeta(offGm, mskGm, invGm, capGm, geomW, edgeW);
        }
#else
        (void)srcGm;
        (void)offGm;
        (void)dstGm;
        (void)mskGm;
        (void)invGm;
        (void)capGm;
        (void)geomW;
        (void)edgeW;
        (void)workers;
#endif
    }
};

}

#endif
