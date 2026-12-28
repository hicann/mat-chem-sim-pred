/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_DEKKER_CUBE_H
#define KUNIT_SG_DEKKER_CUBE_H

#include "kunit_sg_sram.h"

namespace sg_kunit {

#ifdef __DAV_C220_CUBE__
struct DekkerCubePlan {
    int32_t nSub;
    int32_t gShift;
    int32_t gMask;
    int32_t nStrip;
    int32_t tmTot;
    int32_t tm0;
    int32_t tm1;
    int32_t mBase;
    int32_t pan1Rot;
    int32_t nDim;
    int64_t aSliceEl;
    int64_t bPanEl;
    int64_t perSliceEl;
    int64_t aRowOff;
    bool active;
};

__aicore__ static inline void FetchDekkerL1Slice(
    int32_t slot, int32_t pan, int32_t slIdx, const DekkerCubePlan& p, __gm__ half* wBase)
{
    const int32_t realSl = (pan == 1) ? SafeMod32(slIdx + p.pan1Rot, p.nSub) : slIdx;
    __gm__ half* wSl = wBase + static_cast<int64_t>(realSl) * p.perSliceEl;
    __gm__ half* wB = wSl + 2LL * p.aSliceEl + static_cast<int64_t>(p.nStrip * 2 + pan) * (2LL * p.bPanEl);
    copy_gm_to_cbuf_multi_nd2nz_b16(SgCubeArena::DekL1B(slot), wB,
        0, 2, 64, 128, static_cast<uint16_t>(p.bPanEl), 128, 64, 1, static_cast<uint16_t>(p.bPanEl));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + slot);
    copy_gm_to_cbuf_multi_nd2nz_b16(SgCubeArena::DekL1AHi(slot), wSl + p.aRowOff,
        0, 1, static_cast<uint16_t>(p.tmTot), 64, 0, 64, static_cast<uint16_t>(p.tmTot), 1, 0);
    copy_gm_to_cbuf_multi_nd2nz_b16(SgCubeArena::DekL1ALo(slot), wSl + p.aSliceEl + p.aRowOff,
        0, 1, static_cast<uint16_t>(p.tmTot), 64, 0, 64, static_cast<uint16_t>(p.tmTot), 1, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
}

__aicore__ static inline void LoadDekkerL0FromL1(int32_t cur, const DekkerCubePlan& p)
{
    const uint32_t m0Blks = static_cast<uint32_t>(p.tm0 >> 4);
    const uint32_t m1Blks = static_cast<uint32_t>(p.tm1 >> 4);
    const uint16_t mTotBlks = static_cast<uint16_t>(p.tmTot >> 4);
    __cbuf__ half* l1BHi = SgCubeArena::DekL1B(cur);
    __cbuf__ half* l1BLo = l1BHi + p.bPanEl;
    __cbuf__ half* l1AHi = SgCubeArena::DekL1AHi(cur);
    __cbuf__ half* l1ALo = SgCubeArena::DekL1ALo(cur);
    __cb__ half* bH = SgCubeArena::DekBH(cur);
    __cb__ half* bL = SgCubeArena::DekBL(cur);
    const int32_t evB = cur ? 3 : 2;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + cur);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evB);
    for (uint32_t k = 0U; k < 4U; ++k) {
        load_cbuf_to_cb(bH + k * 2048U, l1BHi + k * 256U, 0, 8, 4, 0, 0, true, inc);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    for (uint32_t r = 0U; r < m0Blks; ++r) {
        load_cbuf_to_ca(SgCubeArena::DekA0H() + r * 1024U, l1AHi + r * 256U, 0, 4, mTotBlks, 0, 0, false, inc);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);

    for (uint32_t k = 0U; k < 4U; ++k) {
        load_cbuf_to_cb(bL + k * 2048U, l1BLo + k * 256U, 0, 8, 4, 0, 0, true, inc);
    }
    for (uint32_t r = 0U; r < m0Blks; ++r) {
        load_cbuf_to_ca(SgCubeArena::DekA0L() + r * 1024U, l1ALo + r * 256U, 0, 4, mTotBlks, 0, 0, false, inc);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    for (uint32_t r = 0U; r < m1Blks; ++r) {
        load_cbuf_to_ca(SgCubeArena::DekA1H() + r * 1024U,
            l1AHi + (m0Blks + r) * 256U, 0, 4, mTotBlks, 0, 0, false, inc);
        load_cbuf_to_ca(SgCubeArena::DekA1L() + r * 1024U,
            l1ALo + (m0Blks + r) * 256U, 0, 4, mTotBlks, 0, 0, false, inc);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(cur);
}

__aicore__ static inline void ComputeDekkerHalves(
    int32_t cur, int32_t pan, bool isFirst, bool isLast, const DekkerCubePlan& p, __gm__ float* gmC)
{
    __cb__ half* bH = SgCubeArena::DekBH(cur);
    __cb__ half* bL = SgCubeArena::DekBL(cur);
    const int32_t evB = cur ? 3 : 2;
    const int32_t n0 = (p.nStrip * 2 + pan) * 128;

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
    if (isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    mad(SgCubeArena::L0C(0), SgCubeArena::DekA0H(), bH, static_cast<uint16_t>(p.tm0), 64, 128, 0, false, 0, isFirst);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    mad(SgCubeArena::L0C(0), SgCubeArena::DekA0H(), bL, static_cast<uint16_t>(p.tm0), 64, 128, 0, false, 0, false);
    mad(SgCubeArena::L0C(0), SgCubeArena::DekA0L(), bH, static_cast<uint16_t>(p.tm0), 64, 128, 0, false, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    if (isLast) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        StoreFixpipeF32(gmC + static_cast<int64_t>(p.mBase) * p.nDim + n0,
            SgCubeArena::L0C(0), 128, p.tm0, p.nDim, p.tm0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
    if (isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    }
    if (p.tm1 > 0) {
        mad(SgCubeArena::L0C(1), SgCubeArena::DekA1H(), bH,
            static_cast<uint16_t>(p.tm1), 64, 128, 0, false, 0, isFirst);
        mad(SgCubeArena::L0C(1), SgCubeArena::DekA1H(), bL, static_cast<uint16_t>(p.tm1), 64, 128, 0, false, 0, false);
        mad(SgCubeArena::L0C(1), SgCubeArena::DekA1L(), bH, static_cast<uint16_t>(p.tm1), 64, 128, 0, false, 0, false);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evB);
    if (isLast) {
        if (p.tm1 > 0) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
            StoreFixpipeF32(gmC + static_cast<int64_t>(p.mBase + p.tm0) * p.nDim + n0,
                SgCubeArena::L0C(1), 128, p.tm1, p.nDim, p.tm1);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    }
}

__aicore__ static inline DekkerCubePlan BuildDekkerCubePlan(
    const SgKernelCfg& cfg, int32_t cid, int32_t numCores)
{
    DekkerCubePlan p{};
    p.nSub = cfg.k >> 6;
    p.gShift = (p.nSub >= 16) ? 2 : 1;
    p.gMask = (1 << p.gShift) - 1;
    p.nDim = cfg.n;
    const int32_t nNPan = cfg.n >> 7;
    const int32_t nNGrp = cfg.n >> 8;
    const int32_t mGrp = SafeDiv32(numCores, nNGrp);
    const int32_t mStrip = SafeDiv32(cid, nNGrp);
    p.nStrip = cid - mStrip * nNGrp;
    p.active = (mGrp > 0) && (mStrip < mGrp) && (p.nStrip < nNGrp);
    p.aSliceEl = static_cast<int64_t>(cfg.m) * 64;
    p.bPanEl = 64LL * 128LL;
    p.perSliceEl = 2LL * p.aSliceEl + static_cast<int64_t>(nNPan) * (2LL * p.bPanEl);
    if (p.active) {
        const int32_t m16 = cfg.m >> 4;
        const int32_t q16 = SafeDiv32(m16, mGrp);
        const int32_t r16 = m16 - q16 * mGrp;
        p.tmTot = (q16 + ((mStrip < r16) ? 1 : 0)) << 4;
        p.mBase = (mStrip * q16 + ((mStrip < r16) ? mStrip : r16)) << 4;
        p.tm0 = (((p.tmTot >> 4) + 1) >> 1) << 4;
        p.tm1 = p.tmTot - p.tm0;
        p.pan1Rot = SafeMod32(cid * 3, p.nSub);
        p.aRowOff = static_cast<int64_t>(p.mBase) * 64;
    }
    return p;
}

__aicore__ static inline void RunDekkerCubeActive(
    const DekkerCubePlan& p, __gm__ half* wBase, __gm__ float* gmC)
{
    set_nd_para(0x1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);

    AscendC::CrossCoreWaitFlag(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    FetchDekkerL1Slice(0, 0, 0, p, wBase);

    int32_t ring = 0;
    const int32_t totSteps = p.nSub << 1;
    #pragma clang loop unroll(disable)
    for (int32_t step = 0; step < totSteps; ++step) {
        const int32_t pan = (step < p.nSub) ? 0 : 1;
        const int32_t sl = (step < p.nSub) ? step : (step - p.nSub);
        const int32_t cur = ring;
        const int32_t nxt = cur ^ 1;
        if (step + 1 < totSteps) {
            const int32_t nPan = (step + 1 < p.nSub) ? 0 : 1;
            const int32_t nSl = (step + 1 < p.nSub) ? (step + 1) : (step + 1 - p.nSub);
            if (nPan == 0 && (nSl & p.gMask) == 0) {
                AscendC::CrossCoreWaitFlag(static_cast<uint16_t>(1 + ((nSl >> p.gShift) & 1)));
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nxt);
            FetchDekkerL1Slice(nxt, nPan, nSl, p, wBase);
        }
        LoadDekkerL0FromL1(cur, p);
        ComputeDekkerHalves(cur, pan, (sl == 0), (sl + 1 == p.nSub), p, gmC);
        ring = nxt;
    }
    DrainDualPipeFlags();
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
}

__aicore__ static inline void RunDekkerCube(
    GM_ADDR rawC, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t numCores = static_cast<int32_t>(get_block_num());
    const DekkerCubePlan p = BuildDekkerCubePlan(cfg, cid, numCores);
    if (p.active) {
        RunDekkerCubeActive(p, reinterpret_cast<__gm__ half*>(rawWs), reinterpret_cast<__gm__ float*>(rawC));
    } else {
        for (int32_t g = 0; g < (p.nSub >> p.gShift); ++g) {
            AscendC::CrossCoreWaitFlag(static_cast<uint16_t>(1 + (g & 1)));
        }
    }
    const int32_t sA = UnpackExpHi(cfg.splitPacked);
    const int32_t sB = UnpackExpLo(cfg.splitPacked);
    if (sA != 0 || sB != 0) {
        AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(0);
        AscendC::CrossCoreWaitFlag(0);
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(3);
    }
}
#endif

}

#endif
