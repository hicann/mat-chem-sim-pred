/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIC_COMPACT_H
#define KUNIT_ME_AIC_COMPACT_H

#include "kunit_me_aic_ops.h"

namespace me_mp_dev {

#ifdef __DAV_C220_CUBE__

struct MeCubeK64Compact {
    __aicore__ __attribute__((always_inline)) static void GatherRowsNz(
        __cbuf__ float* dstL1, const __gm__ float* gmSrc,
        const __gm__ int32_t* idxPtr, int32_t nrows, uint16_t padRows)
    {
        const uint16_t dgap = static_cast<uint16_t>(padRows - 1);
        for (int32_t r = 0; r < nrows; r += 4) {
            copy_gm_to_cbuf(dstL1 + (r + 0) * 8,
                            const_cast<__gm__ float*>(gmSrc + static_cast<int64_t>(idxPtr[r + 0]) * 64),
                            0, 8, 1, 0, dgap, PAD_NONE);
            copy_gm_to_cbuf(dstL1 + (r + 1) * 8,
                            const_cast<__gm__ float*>(gmSrc + static_cast<int64_t>(idxPtr[r + 1]) * 64),
                            0, 8, 1, 0, dgap, PAD_NONE);
            copy_gm_to_cbuf(dstL1 + (r + 2) * 8,
                            const_cast<__gm__ float*>(gmSrc + static_cast<int64_t>(idxPtr[r + 2]) * 64),
                            0, 8, 1, 0, dgap, PAD_NONE);
            copy_gm_to_cbuf(dstL1 + (r + 3) * 8,
                            const_cast<__gm__ float*>(gmSrc + static_cast<int64_t>(idxPtr[r + 3]) * 64),
                            0, 8, 1, 0, dgap, PAD_NONE);
        }
    }

    __aicore__ __attribute__((always_inline)) static void ExpandRowBand(
        __cb__ float* cbOut, __cbuf__ float* l1Band)
    {
        for (int32_t r = 0; r < 8; r += 2) {
            uint64_t fm0 = 1ULL | (1ULL << 16) | (static_cast<uint64_t>(r) << 32) |
                           (static_cast<uint64_t>(7 - r) << 40);
            uint64_t fm1 = 1ULL | (1ULL << 16) | (static_cast<uint64_t>(r + 1) << 32) |
                           (static_cast<uint64_t>(6 - r) << 40);
            set_fmatrix(fm0);
            set_fmatrix_b(fm1);
            img2colv2_cbuf_to_cb(cbOut + r * 1024, l1Band + r * 64, 64, 8, 0, 0,
                                 1, 1, 1, 1, 1, 1, false, false, false, false, 64);
            img2colv2_cbuf_to_cb(cbOut + (r + 1) * 1024, l1Band + (r + 1) * 64, 64, 8, 0, 0,
                                 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
            pipe_barrier(PIPE_MTE1);
        }
    }

    __aicore__ __attribute__((always_inline)) static void GemmK1Bands(
        __cc__ float* dstC, __ca__ float* srcA, __cbuf__ float* l1W,
        __cb__ float* cb0, __cb__ float* cb1, uint16_t mRows, int32_t nbands, bool zeroInit)
    {
        const uint32_t kstep = (static_cast<uint32_t>(mRows) >> 4) * 128u;
        ExpandRowBand(cb0, l1W);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        for (int32_t b = 0; b < nbands; ++b) {
            int32_t cur = b & 1;
            int32_t nxt = cur ^ 1;
            __cb__ float* bCur = (cur != 0) ? cb1 : cb0;
            __cb__ float* bNxt = (nxt != 0) ? cb1 : cb0;
            if (b + 1 < nbands) {
                if (b >= 1) {
                    wait_flag(PIPE_M, PIPE_MTE1, (nxt == 0) ? EVENT_ID0 : EVENT_ID1);
                }
                ExpandRowBand(bNxt, l1W + (b + 1) * 512);
                set_flag(PIPE_MTE1, PIPE_M, (nxt == 0) ? EVENT_ID0 : EVENT_ID1);
            }
            wait_flag(PIPE_MTE1, PIPE_M, (cur == 0) ? EVENT_ID0 : EVENT_ID1);
            __ca__ float* aPtr = srcA + static_cast<uint32_t>(b) * kstep;
            for (int32_t r = 0; r < 8; ++r) {
                bool zInit = zeroInit && (b == 0) && (r == 0);
                mad(dstC, aPtr, bCur + r * 1024, mRows, 8, 64, 0, false, 0, zInit);
                if (mRows < 48) {
                    pipe_barrier(PIPE_M);
                }
            }
            set_flag(PIPE_M, PIPE_MTE1, (cur == 0) ? EVENT_ID0 : EVENT_ID1);
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        pipe_barrier(PIPE_M);
    }

    __aicore__ __attribute__((always_inline)) static void PrefetchInputs(
        const MeExecArgs& args, int32_t eLo, int32_t eCnt, int32_t nLo, int32_t nCnt)
    {
        auto* gn = (__gm__ const float*)args.gmNode;
        auto* gei = (__gm__ const int32_t*)args.gmEi;
        auto* gea = (__gm__ const float*)args.gmEa;
        const uint16_t ue = static_cast<uint16_t>(eCnt);
        const uint16_t un = static_cast<uint16_t>(nCnt);
        if (eCnt > 0) {
            copy_gm_to_cbuf((__cbuf__ float*)131072u, (__gm__ float*)args.gmWe, 0, 1, 512, 0, 0, PAD_NONE);
            GatherRowsNz((__cbuf__ float*)0u, gn, gei + eLo, eCnt, ue);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            copy_gm_to_cbuf((__cbuf__ float*)131072u + 4096, (__gm__ float*)args.gmWe + 4096,
                            0, 1, 1024, 0, 0, PAD_NONE);
            copy_gm_to_cbuf_multi_nd2nz_b32s((__cbuf__ float*)65536u,
                                             const_cast<__gm__ float*>(gea + static_cast<int64_t>(eLo) * 64),
                                             0, 1, ue, 64, 0, 64, ue, 1, 0);
            GatherRowsNz((__cbuf__ float*)32768u, gn, gei + args.numEdges + eLo, eCnt, ue);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        if (nCnt > 0) {
            copy_gm_to_cbuf_multi_nd2nz_b32s((__cbuf__ float*)180224u, (__gm__ float*)args.gmWn,
                                             0, 1, 128, 64, 0, 64, 128, 1, 0);
            copy_gm_to_cbuf_multi_nd2nz_b32s((__cbuf__ float*)98304u,
                                             const_cast<__gm__ float*>(gn + static_cast<int64_t>(nLo) * 64),
                                             0, 1, un, 64, 0, 64, un, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }

    __aicore__ __attribute__((always_inline)) static void RunNodePhase(
        GM_ADDR gmNout, int32_t nLo, int32_t nCnt)
    {
        const uint16_t un = static_cast<uint16_t>(nCnt);
        __cbuf__ float* l1An = (__cbuf__ float*)98304u;
        __cbuf__ float* l1Ag = (__cbuf__ float*)114688u;
        __cbuf__ float* l1Wn = (__cbuf__ float*)180224u;
        __ca__ float* l0a0 = (__ca__ float*)0u;
        __cb__ float* bWnn = (__cb__ float*)0u;
        __cb__ float* bWng = (__cb__ float*)16384u;
        __cc__ float* ccN = (__cc__ float*)32768u;
        if (nCnt > 0) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            set_fmatrix_b(128ULL | (1ULL << 16));
            img2colv2_cbuf_to_cb(bWnn, l1Wn, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
            img2colv2_cbuf_to_cb(bWng, l1Wn + 512, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
            MeLoadL1ToL0A(l0a0, l1An, un, 64);
            MeAicSyncMte1ToM(0, false);
            mad(ccN, l0a0, bWnn, un, 64, 64, 0, false, 0, true);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        AscendC::CrossCoreWaitFlag(14);
        if (nCnt > 0) {
            copy_gm_to_cbuf_multi_nd2nz_b32s(l1Ag, (__gm__ float*)gmNout + static_cast<int64_t>(nLo) * 64,
                                             0, 1, un, 64, 0, 64, un, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            MeLoadL1ToL0A(l0a0, l1Ag, un, 64);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            if (un < 48) {
                pipe_barrier(PIPE_M);
            }
            mad(ccN, l0a0, bWng, un, 64, 64, 0, false, 0, false);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
            copy_matrix_cc_to_gm((__gm__ float*)gmNout + static_cast<int64_t>(nLo) * 64, ccN,
                                 0, 64, un, 64, un, 0, QuantMode_t::NoQuant, 0, 0, 1);
        }
    }

    __aicore__ __attribute__((always_inline)) static void Execute(const MeExecArgs& args)
    {
        AscendC::SetHF32Mode(false);
        set_nd_para(0x1);
        set_l3d_rpt(1ULL << 16);
        set_padding(0);
        int32_t eLo = 0;
        int32_t eHi = 0;
        int32_t nLo = 0;
        int32_t nHi = 0;
        MeSplitBlkShift(args.numEdges, 4, args.blkId, args.numAic, eLo, eHi);
        MeSplitBlkShift(args.numNodes, 4, args.blkId, args.numAic, nLo, nHi);
        const int32_t eCnt = eHi - eLo;
        const int32_t nCnt = nHi - nLo;
        PrefetchInputs(args, eLo, eCnt, nLo, nCnt);
        if (eCnt > 0) {
            const uint16_t ue = static_cast<uint16_t>(eCnt);
            const uint8_t k8e = static_cast<uint8_t>(8 * (ue >> 4));
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            load_cbuf_to_ca((__ca__ float*)0u, (__cbuf__ float*)0u, 0, k8e, 1, 0, 0, false, inc);
            GemmK1Bands((__cc__ float*)0u, (__ca__ float*)0u, (__cbuf__ float*)131072u,
                        (__cb__ float*)0u, (__cb__ float*)32768u, ue, 8, true);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            load_cbuf_to_ca((__ca__ float*)0u, (__cbuf__ float*)32768u, 0, k8e, 1, 0, 0, false, inc);
            load_cbuf_to_ca((__ca__ float*)0u + static_cast<uint32_t>(k8e) * 128u,
                            (__cbuf__ float*)65536u, 0, k8e, 1, 0, 0, false, inc);
            GemmK1Bands((__cc__ float*)0u, (__ca__ float*)0u, (__cbuf__ float*)131072u + 4096,
                        (__cb__ float*)0u, (__cb__ float*)32768u, ue, 16, false);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
            copy_matrix_cc_to_gm((__gm__ float*)args.gmEout + static_cast<int64_t>(eLo) * 64,
                                 (__cc__ float*)0u, 0, 64, ue, 64, ue, 0, QuantMode_t::NoQuant, 0, 0, 1);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        RunNodePhase(args.gmNout, nLo, nCnt);
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(15);
        pipe_barrier(PIPE_ALL);
    }
};

#endif

}

#endif
