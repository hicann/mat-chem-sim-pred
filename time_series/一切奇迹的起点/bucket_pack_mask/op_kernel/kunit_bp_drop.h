/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_DROP_H
#define QIJI_BP_KUNIT_DROP_H

#include "kunit_bp_codec.h"

namespace qiji_bp_dev {

struct BpDropLaneEngine {
    __aicore__ __attribute__((always_inline)) static int32_t StepMeta(
        int32_t prev, int32_t cur, uint32_t maxLen, int32_t& acc)
    {
        const int32_t len = cur - prev;
        if (len > 0 && static_cast<uint32_t>(len) <= maxLen) {
            const int32_t r = acc;
            acc += len;
            return r;
        }
        return -1;
    }

#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((always_inline)) static void GatherDropLoop(
        __gm__ const int32_t* __restrict__ offGm,
        __ubuf__ uint32_t* ud, __ubuf__ uint64_t* ut, __ubuf__ uint8_t* us,
        int32_t bsz, int32_t nc, uint32_t maxLen, uint32_t outN)
    {
        int32_t prev = offGm[0];
        int32_t dstE = 0;
        int32_t srcE = prev * nc;
        int32_t b = 0;
        do {
            const int32_t cur = offGm[b + 1];
            const int32_t len = cur - prev;
            const int32_t nxtE = cur * nc;
            if (len > 0 && static_cast<uint32_t>(len) <= maxLen) {
                const uint32_t lo = static_cast<uint32_t>(dstE);
                uint32_t hi = lo + static_cast<uint32_t>(nxtE - srcE);
                if (hi > outN) {
                    hi = outN;
                }
                if (lo < hi) {
                    BpGatherEmitter<false>::GatherSlice(ud, ut, us, srcE, dstE, hi - lo);
                }
                dstE += (nxtE - srcE);
            }
            prev = cur;
            srcE = nxtE;
            ++b;
        } while (b < bsz);
    }

    __aicore__ __attribute__((always_inline)) static void RunData(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        uint64_t shapeW, uint32_t maxLen)
    {
        const int32_t cap = static_cast<int32_t>(shapeW & 0xFFFFu);
        const int32_t nc = static_cast<int32_t>((shapeW >> 24) & 0xFFFFu);
        const int32_t nr = static_cast<int32_t>((shapeW >> 40) & 0xFFFFu);
        const int32_t bsz = static_cast<int32_t>((shapeW >> 56) & 0xFFu);
        const uint32_t inB = static_cast<uint32_t>(nr * nc * 4);
        const uint32_t outN = static_cast<uint32_t>(cap * nc);
        const uint32_t outB = outN * 4u;

        __ubuf__ uint32_t* ud = reinterpret_cast<__ubuf__ uint32_t*>(0);
        __ubuf__ uint64_t* ut = reinterpret_cast<__ubuf__ uint64_t*>(256);
        __ubuf__ uint8_t* us = reinterpret_cast<__ubuf__ uint8_t*>(768);

        copy_gm_to_ubuf(us, const_cast<__gm__ uint8_t*>(srcGm),
                        0, 1, static_cast<uint16_t>((inB + 31u) >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        BpGatherEmitter<false>::BuildTable(ut, outN);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        GatherDropLoop(offGm, ud, ut, us, bsz, nc, maxLen, outN);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ uint32_t*>(dstGm), ud, 0, 1, outB, 0, 0, 0, 0);
    }

    __aicore__ __attribute__((always_inline)) static void RunMetaFast(
        __gm__ const int32_t* __restrict__ offGm, __ubuf__ int32_t* ui,
        int32_t bsz, uint32_t maxLen, int32_t& acc)
    {
        __gm__ const uint64_t* p64 = reinterpret_cast<__gm__ const uint64_t*>(offGm);
        const uint64_t q0 = p64[0];
        const uint64_t q1 = p64[1];
        const uint64_t q2 = p64[2];
        const int32_t y0 = static_cast<int32_t>(q0);
        const int32_t y1 = static_cast<int32_t>(q0 >> 32);
        const int32_t y2 = static_cast<int32_t>(q1);
        const int32_t y3 = static_cast<int32_t>(q1 >> 32);
        const int32_t y4 = static_cast<int32_t>(q2);
        const int32_t y5 = static_cast<int32_t>(q2 >> 32);
        ui[0] = StepMeta(y0, y1, maxLen, acc);
        if (bsz > 1) {
            ui[1] = StepMeta(y1, y2, maxLen, acc);
        }
        if (bsz > 2) {
            ui[2] = StepMeta(y2, y3, maxLen, acc);
        }
        if (bsz > 3) {
            ui[3] = StepMeta(y3, y4, maxLen, acc);
        }
        if (bsz > 4) {
            ui[4] = StepMeta(y4, y5, maxLen, acc);
        }
    }

    __aicore__ __attribute__((always_inline)) static void RunMeta(
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t shapeW, uint32_t maxLen)
    {
        const int32_t cap = static_cast<int32_t>(shapeW & 0xFFFFu);
        const uint32_t flg = static_cast<uint32_t>((shapeW >> 16) & 0xFFu);
        const int32_t bsz = static_cast<int32_t>((shapeW >> 56) & 0xFFu);
        __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ uint64_t* um = reinterpret_cast<__ubuf__ uint64_t*>(256);
        __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(512);
        BpMaskCodec::FillOnesFast(um, cap);
        int32_t acc = 0;
        if ((flg & 8u) != 0u) {
            RunMetaFast(offGm, ui, bsz, maxLen, acc);
        } else {
            int32_t prev = offGm[0];
            int32_t b = 0;
            do {
                const int32_t cur = offGm[b + 1];
                ui[b] = StepMeta(prev, cur, maxLen, acc);
                prev = cur;
                ++b;
            } while (b < bsz);
        }
        uc[0] = acc;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(mskGm, reinterpret_cast<__ubuf__ uint8_t*>(um),
                                 0, 1, static_cast<uint32_t>(cap), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(invGm, ui, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, 4, 0, 0, 0, 0);
    }
#endif

    __aicore__ __attribute__((always_inline)) static void Run(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t shapeW, uint32_t maxLen, int64_t workers)
    {
#ifdef __DAV_C220_VEC__
        const int64_t wid = BpGetWorkerId();
        const int64_t nwk = BpGetWorkerCount(workers);
        if (wid == 0) {
            RunData(srcGm, offGm, dstGm, shapeW, maxLen);
            if (nwk == 1) {
                BpSyncAllPipes();
                RunMeta(offGm, mskGm, invGm, capGm, shapeW, maxLen);
            }
        } else if (wid == 1) {
            RunMeta(offGm, mskGm, invGm, capGm, shapeW, maxLen);
        }
#else
        (void)srcGm;
        (void)offGm;
        (void)dstGm;
        (void)mskGm;
        (void)invGm;
        (void)capGm;
        (void)shapeW;
        (void)maxLen;
        (void)workers;
#endif
    }
};

}

#endif
