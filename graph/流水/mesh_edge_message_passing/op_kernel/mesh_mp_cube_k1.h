/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_CUBE_K1_H
#define MESH_MP_CUBE_K1_H

#include "mesh_mp_vu_base.h"

namespace ls82_mm {

#ifdef __DAV_C220_CUBE__

struct Ls82K1FixCfg {
    __cbuf__ float* l1WeAll;
    __cbuf__ float* l1WnAll;
    __gm__ const float* gmAnz;
    __gm__ float* gmEoEx;
    __gm__ const int32_t* gmLoc;
    int32_t aicId;
};

static __aicore__ inline void ls82_c_k1wav(
    __cc__ float* l0C0, __ca__ float* l0Slot, __cb__ float* cMatB, int32_t kBase, int32_t lo, int32_t hi) {
    for (int32_t lk = lo; lk < hi; ++lk) {
        const int32_t kg = kBase + lk;
        __ca__ float* aPtr = l0Slot + (lk << 7);
        __cb__ float* bPtr = cMatB + (kg >> 3) * 512;
        const bool isInit = (kg == 0);
        m82_vu::mm_rt<true, false>(16, 8, 16, 0, isInit, aPtr, bPtr + 0, l0C0 + 0);
        m82_vu::mm_rt<true, false>(16, 8, 16, 0, isInit, aPtr, bPtr + 128, l0C0 + 256);
        m82_vu::mm_rt<true, false>(16, 8, 16, 0, isInit, aPtr, bPtr + 256, l0C0 + 512);
        m82_vu::mm_rt<true, false>(16, 8, 16, 0, isInit, aPtr, bPtr + 384, l0C0 + 768);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_k1_chunk(
    __cc__ float* l0C0, __cb__ float* cMatB, __gm__ const float* anzPtr,
    __cbuf__ float* const* l1Slots, __ca__ float* const* l0Slots,
    const event_t* ev, int32_t ch, int32_t nCh) {
    const int32_t cur = ch & 1;
    const int32_t nxt = cur ^ 1;
    const int32_t kBase = ch * 64;
    m82_vu::wf<PIPE_MTE1, PIPE_M>(ev[cur]);
    ls82_c_k1wav(l0C0, l0Slots[cur], cMatB, kBase, 0, 16);
    if (ch + 1 < nCh) {
        m82_vu::xw((ch == 0) ? 4 : 5);
        if (ch >= 1) {
            m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(ev[nxt]);
        }
        m82_vu::ldc<PAD_NONE>(1, 1024, 0, 0, 0, const_cast<__gm__ float*>(anzPtr + (ch + 1) * 8192), l1Slots[nxt]);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(ev[nxt]);
    }
    ls82_c_k1wav(l0C0, l0Slots[cur], cMatB, kBase, 16, 48);
    if (ch + 1 < nCh) {
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[nxt]);
        if (ch >= 1) {
            m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[nxt]);
        }
        m82_vu::lca<false, inc>(64, 1, 0, 0, 0, l1Slots[nxt], l0Slots[nxt]);
        if (ch + 2 < nCh) {
            m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID0);
        }
        m82_vu::sf<PIPE_MTE1, PIPE_M>(ev[nxt]);
    }
    ls82_c_k1wav(l0C0, l0Slots[cur], cMatB, kBase, 48, 64);
    if (ch + 2 < nCh) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_k1_waves(
    __cc__ float* l0C0, __cb__ float* cMatB, __gm__ const float* anzPtr, __gm__ float* eoDst,
    __cbuf__ float* const* l1Slots, __ca__ float* const* l0Slots,
    const event_t* ev, int32_t waves, int32_t nCh) {
    for (int32_t w = 0; w < waves; ++w) {
        m82_vu::xw(10);
        m82_vu::ldc<PAD_NONE>(1, 1024, 0, 0, 0, const_cast<__gm__ float*>(anzPtr), l1Slots[0]);
        m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        m82_vu::lca<false, inc>(64, 1, 0, 0, 0, l1Slots[0], l0Slots[0]);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        for (int32_t ch = 0; ch < nCh; ++ch) {
            ls82_c_k1_chunk(l0C0, cMatB, anzPtr, l1Slots, l0Slots, ev, ch, nCh);
        }
        m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID2);
        copy_matrix_cc_to_gm(eoDst, l0C0, 0, 64, 16, 64, 16, 0, NoQuant, 0, false, true);
        m82_vu::sy<PIPE_FIX, PIPE_M>(EVENT_ID2);
        m82_vu::xs<0x2, PIPE_FIX>(11);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_c_k1fix(Ls82K1FixCfg a) {
    __cbuf__ float* l1Slots[2] = {
        reinterpret_cast<__cbuf__ float*>(81920), reinterpret_cast<__cbuf__ float*>(114688)
    };
    __ca__ float* l0Slots[2] = {
        reinterpret_cast<__ca__ float*>(0), reinterpret_cast<__ca__ float*>(32768)
    };
    __cb__ float* cMatB = reinterpret_cast<__cb__ float*>(0);
    __cc__ float* l0C0 = reinterpret_cast<__cc__ float*>(0);

    m82_vu::xw(10);
    __gm__ const int32_t* loc0 = a.gmLoc + static_cast<int64_t>(a.aicId * 2 + 0) * 6400LL;
    __gm__ const int32_t* loc1 = a.gmLoc + static_cast<int64_t>(a.aicId * 2 + 1) * 6400LL;
    dcci(reinterpret_cast<__gm__ int64_t*>(const_cast<__gm__ int32_t*>(loc0)),
         cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dcci(reinterpret_cast<__gm__ int64_t*>(const_cast<__gm__ int32_t*>(loc1)),
         cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    const int32_t totRep = loc0[0] + loc1[0];
    const int32_t totTrig = loc0[1] + loc1[1];
    const int32_t edgeWaves = (totRep + 15) >> 4;
    const int32_t nodeWaves = (totTrig > 4) ? ((totTrig + 15) >> 4) : 0;
    m82_vu::xs<0x2, PIPE_FIX>(12);
    if (edgeWaves <= 0 && nodeWaves <= 0) {
        return;
    }

    __gm__ const float* anzPtr = a.gmAnz + static_cast<int64_t>(a.aicId) * 24576LL;
    __gm__ float* eoDst = a.gmEoEx + static_cast<int64_t>(a.aicId) * 1024LL;
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };

    if (edgeWaves > 0) {
        m82_vu::pb<PIPE_ALL>();
        ls82_c_w2l0b(cMatB, a.l1WeAll, 192, 64);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
        ls82_c_k1_waves(l0C0, cMatB, anzPtr, eoDst, l1Slots, l0Slots, ev, edgeWaves, 3);
    }
    if (nodeWaves > 0) {
        m82_vu::pb<PIPE_ALL>();
        ls82_c_w2l0b(cMatB, a.l1WnAll, 128, 64);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
        m82_vu::xw(6);
        m82_vu::xs<0x2, PIPE_FIX>(12);
        ls82_c_k1_waves(l0C0, cMatB, anzPtr, eoDst, l1Slots, l0Slots, ev, nodeWaves, 2);
    }
}

static __aicore__ inline void ls82_c_gathk(
    __cbuf__ float* l1Dst, __gm__ const float* gmNode, __gm__ const int32_t* gmIdx,
    int32_t rBeg, int32_t rEnd, uint16_t padRows) {
    const uint16_t gap = static_cast<uint16_t>(padRows - 1);
    for (int32_t r = rBeg; r < rEnd; r += 2) {
        m82_vu::ldc<PAD_NONE>(8, 1, 0, gap, 0,
                              const_cast<__gm__ float*>(gmNode + static_cast<int64_t>(gmIdx[r + 0]) * 64),
                              l1Dst + (r + 0) * 8);
        m82_vu::ldc<PAD_NONE>(8, 1, 0, gap, 0,
                              const_cast<__gm__ float*>(gmNode + static_cast<int64_t>(gmIdx[r + 1]) * 64),
                              l1Dst + (r + 1) * 8);
    }
}

static __aicore__ inline void ls82_c_exp1h(__cb__ float* l0bSlot, __cbuf__ float* l1WBlk) {
    for (int32_t r = 0; r < 8; r += 2) {
        const uint64_t fmA = 1ULL | (1ULL << 16) |
            (static_cast<uint64_t>(r) << 32) | (static_cast<uint64_t>(7 - r) << 40);
        const uint64_t fmB = 1ULL | (1ULL << 16) |
            (static_cast<uint64_t>(r + 1) << 32) | (static_cast<uint64_t>(6 - r) << 40);
        set_fmatrix(fmA);
        set_fmatrix_b(fmB);
        img2colv2_cbuf_to_cb(l0bSlot + (r + 0) * 1024, l1WBlk + (r + 0) * 64,
                            64, 8, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, 64);
        img2colv2_cbuf_to_cb(l0bSlot + (r + 1) * 1024, l1WBlk + (r + 1) * 64,
                            64, 8, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    }
}

static __aicore__ inline void ls82_c_ldka(__ca__ float* cMatA, __cbuf__ float* sBufA, uint16_t ePad, uint16_t eMadM) {
    const uint32_t et = static_cast<uint32_t>(ePad >> 4);
    const uint32_t em = static_cast<uint32_t>(eMadM >> 4);
    if (eMadM == ePad) {
        m82_vu::lca<false, inc>(static_cast<uint8_t>(et * 8), 1, 0, 0, 0, sBufA, cMatA);
    } else {
        for (uint32_t kt = 0; kt < 8; ++kt) {
            m82_vu::lca<false, inc>(static_cast<uint8_t>(et), 1, 0, 0, 0,
                                    sBufA + kt * (et * 128U), cMatA + kt * (em * 128U));
        }
    }
}

static __aicore__ inline void ls82_c_exk1(
    __cc__ float* cAcc, __ca__ float* cMatA, __cbuf__ float* l1W,
    __cb__ float* l0B0, __cb__ float* l0B1, uint16_t mPad, bool resetAcc, bool preExpanded) {
    const uint32_t kStep = (static_cast<uint32_t>(mPad) >> 4) * 128U;
    if (!preExpanded) {
        ls82_c_exp1h(l0B0, l1W);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        ls82_c_exp1h(l0B1, l1W + 512);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
    }
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    for (int32_t kb = 0; kb < 8; ++kb) {
        const int32_t cs = kb & 1;
        const int32_t ns = cs ^ 1;
        __cb__ float* curB = (cs == 0) ? l0B0 : l0B1;
        __cb__ float* nxtB = (ns == 0) ? l0B0 : l0B1;
        if (kb >= 1 && kb < 7) {
            m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[ns]);
            ls82_c_exp1h(nxtB, l1W + (kb + 1) * 512);
            m82_vu::sf<PIPE_MTE1, PIPE_M>(ev[ns]);
        }
        m82_vu::wf<PIPE_MTE1, PIPE_M>(ev[cs]);
        __ca__ float* aSlice = cMatA + static_cast<uint32_t>(kb) * kStep;
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            m82_vu::mm_rt<false, false>(
                mPad, 8, 64, 0, (resetAcc && kb == 0 && r == 0), aSlice, curB + r * 1024, cAcc);
        }
        m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cs]);
    }
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID1);
}

#endif

}  // namespace ls82_mm

#endif  // MESH_MP_CUBE_K1_H
