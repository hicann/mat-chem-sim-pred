/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_DUAL_H
#define QIJI_BP_KUNIT_DUAL_H

#include "kunit_bp_codec.h"

namespace qiji_bp_dev {

template <bool HalfMode>
struct BpDualLaneEngine {
    __aicore__ __attribute__((always_inline)) static int32_t StepMeta(
        int32_t prev, int32_t cur, int32_t cap, int32_t e0, int32_t e1,
        int32_t& n0, int32_t& n1)
    {
        const int32_t len = cur - prev;
        if (len > 0) {
            if (len <= e0) {
                const int32_t r = n0;
                n0 += len;
                return r;
            }
            if (len <= e1) {
                const int32_t r = cap + n1;
                n1 += len;
                return r;
            }
        }
        return -1;
    }

#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((always_inline)) static void GatherLoop(
        __gm__ const int32_t* __restrict__ offGm,
        __ubuf__ uint32_t* ud, __ubuf__ uint64_t* ut, __ubuf__ uint8_t* us,
        int32_t bsz, int32_t nc, int32_t cap, int32_t e0, int32_t e1,
        int32_t& n0, int32_t& n1)
    {
        int32_t prev = offGm[0];
        int32_t p0 = 0;
        int32_t p1 = cap * nc;
        int32_t srcE = prev * nc;
        for (int32_t b = 0; b < bsz; ++b) {
            const int32_t cur = offGm[b + 1];
            const int32_t len = cur - prev;
            const int32_t nxtE = cur * nc;
            int32_t dstE = -1;
            if (len > 0 && len <= e0) {
                dstE = p0;
                p0 += (nxtE - srcE);
                n0 += len;
            } else if (len > 0 && len <= e1) {
                dstE = p1;
                p1 += (nxtE - srcE);
                n1 += len;
            }
            if (dstE >= 0) {
                BpGatherEmitter<HalfMode>::GatherSlice(
                    ud, ut, us, srcE, dstE, static_cast<uint32_t>(nxtE - srcE));
            }
            prev = cur;
            srcE = nxtE;
        }
    }

    __aicore__ __attribute__((always_inline)) static void EmitDataOut(
        __gm__ uint8_t* __restrict__ dstGm, __gm__ int32_t* __restrict__ capGm,
        __ubuf__ uint32_t* ud, __ubuf__ int32_t* uc,
        int32_t n0, int32_t n1, uint32_t flg, uint32_t outB)
    {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        if (HalfMode) {
            *reinterpret_cast<__ubuf__ uint64_t*>(uc) =
                static_cast<uint64_t>(static_cast<uint32_t>(n0)) |
                (static_cast<uint64_t>(static_cast<uint32_t>(n1)) << 32);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
            copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, 8, 0, 0, 0, 0);
        }
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        if (!HalfMode && ((flg & 2u) != 0u)) {
            copy_ubuf_to_gm(dstGm, reinterpret_cast<__ubuf__ uint8_t*>(ud),
                            0, 1, static_cast<uint16_t>(outB >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ uint32_t*>(dstGm), ud, 0, 1, outB, 0, 0, 0, 0);
        }
    }

    __aicore__ __attribute__((always_inline)) static void RunData(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t shapeW, uint64_t limPadW)
    {
        constexpr uint32_t kShift = HalfMode ? 1u : 2u;
        const int32_t dualCap = static_cast<int32_t>(shapeW & 0xFFFFu);
        const uint32_t flg = static_cast<uint32_t>((shapeW >> 16) & 0xFFu);
        const int32_t dualNc = static_cast<int32_t>((shapeW >> 24) & 0xFFFFu);
        const int32_t dualNr = static_cast<int32_t>((shapeW >> 40) & 0xFFFFu);
        const int32_t dualBsz = static_cast<int32_t>((shapeW >> 56) & 0xFFu);
        const int32_t e0 = static_cast<int32_t>(limPadW & 0xFFFFu);
        const int32_t e1 = static_cast<int32_t>((limPadW >> 16) & 0xFFFFu);
        uint32_t pad = static_cast<uint32_t>(limPadW >> 32);
        const uint32_t inB = static_cast<uint32_t>(dualNr * dualNc) << kShift;
        const uint32_t outN = static_cast<uint32_t>(2 * dualCap * dualNc);
        const uint32_t outB = outN << kShift;

        __ubuf__ uint32_t* ud = reinterpret_cast<__ubuf__ uint32_t*>(0);
        __ubuf__ uint64_t* ut = reinterpret_cast<__ubuf__ uint64_t*>(256);
        __ubuf__ uint8_t* us = reinterpret_cast<__ubuf__ uint8_t*>(768);
        __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(17408);

        copy_gm_to_ubuf(us, const_cast<__gm__ uint8_t*>(srcGm),
                        0, 1, static_cast<uint16_t>((inB + 31u) >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(ud, pad, 1, 1, 1, 8, 8);
        BpGatherEmitter<HalfMode>::BuildTable(ut, outN);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        int32_t n0 = 0;
        int32_t n1 = 0;
        GatherLoop(offGm, ud, ut, us, dualBsz, dualNc, dualCap, e0, e1, n0, n1);
        EmitDataOut(dstGm, capGm, ud, uc, n0, n1, flg, outB);
    }

    __aicore__ __attribute__((always_inline)) static void RunMetaFast(
        __gm__ const int32_t* __restrict__ offGm, __ubuf__ int32_t* ui,
        int32_t bsz, int32_t cap, int32_t e0, int32_t e1, int32_t& n0, int32_t& n1)
    {
        __gm__ const uint64_t* p64 = reinterpret_cast<__gm__ const uint64_t*>(offGm);
        const uint64_t q0 = p64[0];
        const uint64_t q1 = p64[1];
        const uint64_t q2 = p64[2];
        const int32_t x0 = static_cast<int32_t>(q0);
        const int32_t x1 = static_cast<int32_t>(q0 >> 32);
        const int32_t x2 = static_cast<int32_t>(q1);
        const int32_t x3 = static_cast<int32_t>(q1 >> 32);
        const int32_t x4 = static_cast<int32_t>(q2);
        ui[0] = StepMeta(x0, x1, cap, e0, e1, n0, n1);
        if (bsz > 1) {
            ui[1] = StepMeta(x1, x2, cap, e0, e1, n0, n1);
        }
        if (bsz > 2) {
            ui[2] = StepMeta(x2, x3, cap, e0, e1, n0, n1);
        }
        if (bsz > 3) {
            ui[3] = StepMeta(x3, x4, cap, e0, e1, n0, n1);
        }
    }

    __aicore__ __attribute__((always_inline)) static void EmitMetaOut(
        __gm__ uint8_t* __restrict__ mskGm, __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm, __ubuf__ int32_t* ui,
        __ubuf__ uint64_t* um, __ubuf__ int32_t* uc,
        int32_t cap, int32_t bsz, uint32_t flg, int32_t n0, int32_t n1)
    {
        if (!HalfMode) {
            *reinterpret_cast<__ubuf__ uint64_t*>(uc) =
                static_cast<uint64_t>(static_cast<uint32_t>(n0)) |
                (static_cast<uint64_t>(static_cast<uint32_t>(n1)) << 32);
        }
        const uint64_t mskBits =
            static_cast<uint64_t>(((1u << n0) - 1u) | (((1u << n1) - 1u) << cap));
        BpMaskCodec::StoreMask32(um, mskBits);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if (HalfMode || ((flg & 4u) != 0u)) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(mskGm),
                                      reinterpret_cast<__ubuf__ uint32_t*>(um),
                                      0, 1, static_cast<uint32_t>(2 * cap), 0, 0, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b8(mskGm, reinterpret_cast<__ubuf__ uint8_t*>(um),
                                     0, 1, static_cast<uint32_t>(2 * cap), 0, 0, 0, 0);
        }
        copy_ubuf_to_gm_align_b32(invGm, ui, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
        if (!HalfMode) {
            copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, 8, 0, 0, 0, 0);
        }
    }

    __aicore__ __attribute__((always_inline)) static void RunMeta(
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t shapeW, uint64_t limPadW)
    {
        const int32_t cap = static_cast<int32_t>(shapeW & 0xFFFFu);
        const uint32_t flg = static_cast<uint32_t>((shapeW >> 16) & 0xFFu);
        const int32_t bsz = static_cast<int32_t>((shapeW >> 56) & 0xFFu);
        const int32_t e0 = static_cast<int32_t>(limPadW & 0xFFFFu);
        const int32_t e1 = static_cast<int32_t>((limPadW >> 16) & 0xFFFFu);
        __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ uint64_t* um = reinterpret_cast<__ubuf__ uint64_t*>(256);
        __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(512);
        int32_t n0 = 0;
        int32_t n1 = 0;
        if ((flg & 8u) != 0u) {
            RunMetaFast(offGm, ui, bsz, cap, e0, e1, n0, n1);
        } else {
            int32_t prev = offGm[0];
            for (int32_t b = 0; b < bsz; ++b) {
                const int32_t cur = offGm[b + 1];
                ui[b] = StepMeta(prev, cur, cap, e0, e1, n0, n1);
                prev = cur;
            }
        }
        EmitMetaOut(mskGm, invGm, capGm, ui, um, uc, cap, bsz, flg, n0, n1);
    }
#endif

    __aicore__ __attribute__((always_inline)) static void Run(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t shapeW, uint64_t limPadW, int64_t workers)
    {
#ifdef __DAV_C220_VEC__
        const int64_t wid = BpGetWorkerId();
        const int64_t nwk = BpGetWorkerCount(workers);
        if (wid == 0) {
            RunData(srcGm, offGm, dstGm, capGm, shapeW, limPadW);
            if (nwk == 1) {
                BpSyncAllPipes();
                RunMeta(offGm, mskGm, invGm, capGm, shapeW, limPadW);
            }
        } else if (wid == 1) {
            RunMeta(offGm, mskGm, invGm, capGm, shapeW, limPadW);
        }
#else
        (void)srcGm;
        (void)offGm;
        (void)dstGm;
        (void)mskGm;
        (void)invGm;
        (void)capGm;
        (void)shapeW;
        (void)limPadW;
        (void)workers;
#endif
    }
};

}

#endif
