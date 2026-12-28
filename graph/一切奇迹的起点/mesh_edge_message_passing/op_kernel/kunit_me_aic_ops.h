/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_AIC_OPS_H
#define KUNIT_ME_AIC_OPS_H

#include "kunit_me_common.h"

namespace me_mp_dev {

#ifdef __DAV_C220_CUBE__

__aicore__ __attribute__((always_inline)) inline void MeLoadL1ToL0A(
    __ca__ float* l0a, __cbuf__ float* l1a, uint16_t mPad, uint16_t kDim)
{
    uint16_t mBlks = mPad >> 4;
    uint16_t kBlks = kDim >> 3;
    for (uint16_t mb = 0; mb < mBlks; ++mb) {
        load_cbuf_to_ca(l0a + static_cast<uint32_t>(mb) * kDim * 16u,
                        l1a + static_cast<uint32_t>(mb) * 128u,
                        0, static_cast<uint8_t>(kBlks), mBlks, 0, 0, false, inc);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicWaitSlotAll(int32_t slot)
{
    if (slot == 0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicWaitSlotMFix(int32_t slot)
{
    if (slot == 0) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    } else {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicSyncMte2To1(int32_t slot)
{
    if (slot == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicSyncMte1ToM(int32_t slot, bool relMte2)
{
    if (slot == 0) {
        if (relMte2) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    } else {
        if (relMte2) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicSyncMToFix(int32_t slot)
{
    if (slot == 0) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    } else {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicSetFixToM(int32_t slot)
{
    if (slot == 0) {
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    } else {
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void MeAicDrainUsed(uint32_t usedMask, bool allPipes)
{
    if ((usedMask & 1u) != 0u) {
        if (allPipes) {
            MeAicWaitSlotAll(0);
        } else {
            MeAicWaitSlotMFix(0);
        }
    }
    if ((usedMask & 2u) != 0u) {
        if (allPipes) {
            MeAicWaitSlotAll(1);
        } else {
            MeAicWaitSlotMFix(1);
        }
    }
}

struct MeAicD64Buffers {
    __cbuf__ float* l1We;
    __cbuf__ float* l1Wn;
    __cbuf__ float* l1A0;
    __cbuf__ float* l1A1;
    __cbuf__ float* l1Nc;
    __cb__ float* bWes;
    __cb__ float* bWed;
    __cb__ float* bWea;
    __cb__ float* bWnn;
    __ca__ float* l0a0;
    __ca__ float* l0a1;
    __cc__ float* co0;
    __cc__ float* co1;
    __cc__ float* co2;
    __cc__ float* co3;
};

__aicore__ __attribute__((always_inline)) inline MeAicD64Buffers MeInitD64Buffers()
{
    MeAicD64Buffers b{};
    b.l1We = (__cbuf__ float*)0u;
    b.l1Wn = (__cbuf__ float*)49152u;
    b.l1A0 = (__cbuf__ float*)81920u;
    b.l1A1 = (__cbuf__ float*)98304u;
    b.l1Nc = (__cbuf__ float*)114688u;
    b.bWes = (__cb__ float*)0u;
    b.bWed = (__cb__ float*)16384u;
    b.bWea = (__cb__ float*)32768u;
    b.bWnn = (__cb__ float*)49152u;
    b.l0a0 = (__ca__ float*)0u;
    b.l0a1 = (__ca__ float*)16384u;
    b.co0 = (__cc__ float*)0u;
    b.co1 = (__cc__ float*)16384u;
    b.co2 = (__cc__ float*)32768u;
    b.co3 = (__cc__ float*)49152u;
    return b;
}

__aicore__ __attribute__((always_inline)) inline void MeAicD64PrefetchNodeTile(
    const MeExecArgs& args, const MeAicD64Buffers& b, int32_t nLo, int32_t nTot, int32_t t, int32_t slot)
{
    int32_t off = t * kMeCubeTile64;
    int32_t cur = (off + kMeCubeTile64 <= nTot) ? kMeCubeTile64 : (nTot - off);
    copy_gm_to_cbuf_multi_nd2nz_b32s(b.l1Nc + t * 4096,
                                     (__gm__ float*)args.gmNode + static_cast<int64_t>(nLo + off) * 64,
                                     0, 1, static_cast<uint16_t>(cur), 64, 0, 64, static_cast<uint16_t>(cur), 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, (slot == 0) ? EVENT_ID0 : EVENT_ID1);
}

__aicore__ __attribute__((always_inline)) inline void MeAicD64PreprojNodes(
    const MeExecArgs& args, const MeAicD64Buffers& b, int32_t nLo, int32_t nTot, int32_t nTiles)
{
    if (nTiles > 0) {
        MeAicD64PrefetchNodeTile(args, b, nLo, nTot, 0, 0);
    }
    int32_t p = 0;
    uint32_t um = 0u;
    for (int32_t t = 0; t < nTiles; ++t) {
        int32_t off = t * kMeCubeTile64;
        int32_t cur = (off + kMeCubeTile64 <= nTot) ? kMeCubeTile64 : (nTot - off);
        int32_t np = 1 - p;
        if (t + 1 < nTiles) {
            MeAicD64PrefetchNodeTile(args, b, nLo, nTot, t + 1, np);
        }
        if ((um & (1u << p)) != 0u) {
            MeAicWaitSlotMFix(p);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE1, (p == 0) ? EVENT_ID0 : EVENT_ID1);
        __ca__ float* l0a = (p == 0) ? b.l0a0 : b.l0a1;
        __cc__ float* cs = (p == 0) ? b.co0 : b.co2;
        __cc__ float* cd = (p == 0) ? b.co1 : b.co3;
        MeLoadL1ToL0A(l0a, b.l1Nc + t * 4096, static_cast<uint16_t>(cur), 64);
        MeAicSyncMte1ToM(p, false);
        mad(cs, l0a, b.bWes, static_cast<uint16_t>(cur), 64, 64, 0, false, 0, true);
        mad(cd, l0a, b.bWed, static_cast<uint16_t>(cur), 64, 64, 0, false, 0, true);
        MeAicSyncMToFix(p);
        copy_matrix_cc_to_gm((__gm__ float*)args.gmEout + static_cast<int64_t>(nLo + off) * 64, cs,
                             0, 64, static_cast<uint16_t>(cur), 64, static_cast<uint16_t>(cur), 0,
                             QuantMode_t::NoQuant, 0, 0, 1);
        copy_matrix_cc_to_gm((__gm__ float*)args.gmEout + static_cast<int64_t>(args.numNodes + nLo + off) * 64, cd,
                             0, 64, static_cast<uint16_t>(cur), 64, static_cast<uint16_t>(cur), 0,
                             QuantMode_t::NoQuant, 0, 0, 1);
        MeAicSetFixToM(p);
        um |= (1u << p);
        p = np;
    }
    MeAicDrainUsed(um, false);
}

template <uint32_t FLAG_ID>
__aicore__ __attribute__((always_inline)) inline void MeAicD64StreamEdges(
    const MeExecArgs& args, const MeAicD64Buffers& b, const MeRange3& rng)
{
    int32_t p = 0;
    uint32_t um = 0u;
    for (int32_t off = 0; off < rng.maxSub; off += kMeCubeTile64) {
        for (int32_t s = 0; s < 2; ++s) {
            int32_t base = (s == 0) ? (rng.lo + off) : (rng.mid + off);
            int32_t lim = (s == 0) ? rng.mid : rng.hi;
            int32_t cur = (base < lim) ? ((base + kMeCubeTile64 <= lim) ? kMeCubeTile64 : (lim - base)) : 0;
            if (cur <= 0) {
                continue;
            }
            if ((um & (1u << p)) != 0u) {
                MeAicWaitSlotAll(p);
            }
            __cbuf__ float* l1a = (p == 0) ? b.l1A0 : b.l1A1;
            __ca__ float* l0a = (p == 0) ? b.l0a0 : b.l0a1;
            __cc__ float* co = (p == 0) ? b.co0 : b.co1;
            copy_gm_to_cbuf_multi_nd2nz_b32s(l1a, (__gm__ float*)args.gmEa + static_cast<int64_t>(base) * 64,
                                             0, 1, static_cast<uint16_t>(cur), 64, 0, 64,
                                             static_cast<uint16_t>(cur), 1, 0);
            MeAicSyncMte2To1(p);
            MeLoadL1ToL0A(l0a, l1a, static_cast<uint16_t>(cur), 64);
            MeAicSyncMte1ToM(p, true);
            mad(co, l0a, b.bWea, static_cast<uint16_t>(cur), 64, 64, 0, false, 0, true);
            MeAicSyncMToFix(p);
            copy_matrix_cc_to_gm((__gm__ float*)args.gmEout + static_cast<int64_t>(base) * 64, co,
                                 0, 64, static_cast<uint16_t>(cur), 64, static_cast<uint16_t>(cur), 0,
                                 QuantMode_t::NoQuant, 0, 0, 1);
            MeAicSetFixToM(p);
            um |= (1u << p);
            p ^= 1;
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_ID);
    }
    MeAicDrainUsed(um, true);
}

__aicore__ __attribute__((always_inline)) inline void MeAicD64NodeUpdate(
    const MeExecArgs& args, const MeAicD64Buffers& b, int32_t nLo, int32_t nTot, int32_t nTiles)
{
    int32_t p = 0;
    uint32_t um = 0u;
    for (int32_t t = 0; t < nTiles; ++t) {
        int32_t off = t * kMeCubeTile64;
        int32_t cur = (off + kMeCubeTile64 <= nTot) ? kMeCubeTile64 : (nTot - off);
        __cbuf__ float* l1g = (p == 0) ? b.l1A0 : b.l1A1;
        __ca__ float* l0a = (p == 0) ? b.l0a0 : b.l0a1;
        __cc__ float* co = (p == 0) ? b.co0 : b.co1;
        if ((um & (1u << p)) != 0u) {
            MeAicWaitSlotAll(p);
        }
        copy_gm_to_cbuf_multi_nd2nz_b32s(l1g, (__gm__ float*)args.gmNout + static_cast<int64_t>(nLo + off) * 64,
                                         0, 1, static_cast<uint16_t>(cur), 64, 0, 64,
                                         static_cast<uint16_t>(cur), 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, (p == 0) ? EVENT_ID0 : EVENT_ID1);
        MeLoadL1ToL0A(l0a, b.l1Nc + t * 4096, static_cast<uint16_t>(cur), 64);
        MeAicSyncMte1ToM(p, false);
        mad(co, l0a, b.bWnn, static_cast<uint16_t>(cur), 64, 64, 0, false, 0, true);
        set_flag(PIPE_M, PIPE_MTE1, (p == 0) ? EVENT_ID0 : EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, (p == 0) ? EVENT_ID0 : EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, (p == 0) ? EVENT_ID0 : EVENT_ID1);
        MeLoadL1ToL0A(l0a, l1g, static_cast<uint16_t>(cur), 64);
        MeAicSyncMte1ToM(p, true);
        mad(co, l0a, b.bWes, static_cast<uint16_t>(cur), 64, 64, 0, false, 0, false);
        MeAicSyncMToFix(p);
        copy_matrix_cc_to_gm((__gm__ float*)args.gmNout + static_cast<int64_t>(nLo + off) * 64, co,
                             0, 64, static_cast<uint16_t>(cur), 64, static_cast<uint16_t>(cur), 0,
                             QuantMode_t::NoQuant, 0, 0, 1);
        MeAicSetFixToM(p);
        um |= (1u << p);
        p ^= 1;
    }
    MeAicDrainUsed(um, true);
}

__aicore__ __attribute__((always_inline)) inline void MeAicD64FrontRun(const MeExecArgs& args)
{
    AscendC::SetHF32Mode(false);
    int32_t gAiv = args.numAic * 2;
    MeRange3 nRng = MeSplitBlk16Pair(0, args.numNodes, args.blkId, gAiv);
    int32_t eLow = 2 * args.numNodes;
    MeRange3 uRng = MeSplitBlk16Pair(eLow, args.numEdges - eLow, args.blkId, gAiv);
    MeRange3 lRng = MeSplitBlk16Pair(0, eLow, args.blkId, gAiv);
    MeAicD64Buffers b = MeInitD64Buffers();

    copy_gm_to_cbuf_multi_nd2nz_b32s(b.l1We, (__gm__ float*)args.gmWe, 0, 1, 192, 64, 0, 64, 192, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    set_fmatrix_b(192ULL | (1ULL << 16));
    img2colv2_cbuf_to_cb(b.bWes, b.l1We, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    img2colv2_cbuf_to_cb(b.bWed, b.l1We + 512, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    img2colv2_cbuf_to_cb(b.bWea, b.l1We + 1024, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);

    int32_t nTot = nRng.hi - nRng.lo;
    int32_t nTiles = (nTot + kMeCubeTile64 - 1) / kMeCubeTile64;
    MeAicD64PreprojNodes(args, b, nRng.lo, nTot, nTiles);

    AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(8);
    copy_gm_to_cbuf_multi_nd2nz_b32s(b.l1Wn, (__gm__ float*)args.gmWn, 0, 1, 128, 64, 0, 64, 128, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    AscendC::CrossCoreWaitFlag(8);
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0);

    MeAicD64StreamEdges<1>(args, b, uRng);
    AscendC::CrossCoreWaitFlag(2);
    MeAicD64StreamEdges<3>(args, b, lRng);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    set_fmatrix_b(128ULL | (1ULL << 16));
    img2colv2_cbuf_to_cb(b.bWnn, b.l1Wn, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    img2colv2_cbuf_to_cb(b.bWes, b.l1Wn + 512, 64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    AscendC::CrossCoreWaitFlag(4);

    MeAicD64NodeUpdate(args, b, nRng.lo, nTot, nTiles);
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(5);
    pipe_barrier(PIPE_ALL);
}

__aicore__ __attribute__((always_inline)) inline void MeAicD32LowNodeStep(
    GM_ADDR gmEa, GM_ADDR gmEout, __cb__ float* l0Wt,
    int32_t pos, int32_t cnt, int32_t p, uint32_t um)
{
    int32_t cp16 = (cnt + 15) & ~15;
    __cbuf__ float* l1a = (p == 0) ? (__cbuf__ float*)16384u : (__cbuf__ float*)49152u;
    __ca__ float* l0a = (p == 0) ? (__ca__ float*)0u : (__ca__ float*)16384u;
    __cc__ float* l0c = (p == 0) ? (__cc__ float*)0u : (__cc__ float*)16384u;
    if ((um & (1u << p)) != 0u) {
        MeAicWaitSlotAll(p);
    }
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1a, (__gm__ float*)gmEa + static_cast<int64_t>(pos) * 32,
                                     0, 1, static_cast<uint16_t>(cnt), 32, 0, 32,
                                     static_cast<uint16_t>(cp16), 1, 0);
    MeAicSyncMte2To1(p);
    MeLoadL1ToL0A(l0a, l1a, static_cast<uint16_t>(cp16), 32);
    MeAicSyncMte1ToM(p, true);
    mad(l0c, l0a, l0Wt, static_cast<uint16_t>(cp16), 32, 32, 0, false, 0, true);
    MeAicSyncMToFix(p);
    copy_matrix_cc_to_gm((__gm__ float*)gmEout + static_cast<int64_t>(pos) * 32, l0c,
                         0, 32, static_cast<uint16_t>(cnt), 32, static_cast<uint16_t>(cp16), 0,
                         QuantMode_t::NoQuant, 0, 0, 1);
    MeAicSetFixToM(p);
}

__aicore__ __attribute__((always_inline)) inline void MeAicD32LowNodeRun(
    GM_ADDR gmEa, GM_ADDR gmWe, GM_ADDR gmEout,
    int32_t s0Lo, int32_t s0Hi, int32_t s1Lo, int32_t s1Hi)
{
    AscendC::SetHF32Mode(false);
    set_fmatrix_b(32ULL | (1ULL << 16));
    __cbuf__ float* l1Wt = (__cbuf__ float*)0u;
    __cb__ float* l0Wt = (__cb__ float*)0u;
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1Wt, (__gm__ float*)gmWe + 2048, 0, 1, 32, 32, 0, 32, 32, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    img2colv2_cbuf_to_cb(l0Wt, l1Wt, 32, 32, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 32);
    pipe_barrier(PIPE_M);

    int32_t p = 0;
    uint32_t um = 0u;
    int32_t leftLen = s0Hi - s0Lo;
    int32_t rightLen = s1Hi - s1Lo;
    int32_t maxLen = (leftLen > rightLen) ? leftLen : rightLen;
    for (int32_t off = 0; off < maxLen; off += kMeCubeTile32) {
        for (int32_t s = 0; s < 2; ++s) {
            int32_t lo = (s == 0) ? s0Lo : s1Lo;
            int32_t hi = (s == 0) ? s0Hi : s1Hi;
            int32_t pos = lo + off;
            if (pos >= hi) {
                continue;
            }
            int32_t cnt = (pos + kMeCubeTile32 <= hi) ? kMeCubeTile32 : (hi - pos);
            MeAicD32LowNodeStep(gmEa, gmEout, l0Wt, pos, cnt, p, um);
            um |= (1u << p);
            p ^= 1;
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(5);
    }
    MeAicDrainUsed(um, true);
    pipe_barrier(PIPE_ALL);
}

#endif

}

#endif
