/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_SWIZZLE_H
#define KUNIT_SG_SWIZZLE_H

#include "kunit_sg_sram.h"

namespace sg_kunit {

#ifdef __DAV_C220_CUBE__
struct SwizTileCoords {
    int32_t bId;
    int32_t mS;
    int32_t nIdx;
    int32_t tm;
    int32_t m0;
    int32_t n0;
    int32_t kOff[4];
};

__aicore__ static inline void DecodeSwizCoords(
    int32_t wid, int32_t mnCount, int32_t nCount, int32_t q16, int32_t r16,
    int32_t nStride, int32_t ks, bool xorBatch, SwizTileCoords& out)
{
    out.bId = SafeDiv32(wid, mnCount);
    const int32_t rem = wid - out.bId * mnCount;
    out.mS = SafeDiv32(rem, nCount);
    out.nIdx = rem - out.mS * nCount;
    out.tm = (q16 + ((out.mS < r16) ? 1 : 0)) << 4;
    out.m0 = (out.mS * q16 + ((out.mS < r16) ? out.mS : r16)) << 4;
    out.n0 = out.nIdx * nStride;
    const int32_t flipH = (xorBatch ? (out.bId ^ out.nIdx) : out.nIdx) & 1;
    const int32_t flipQ = out.mS & 1;
    out.kOff[0] = ((flipH << 1) | flipQ) * ks;
    out.kOff[1] = ((flipH << 1) | (flipQ ^ 1)) * ks;
    out.kOff[2] = (((flipH ^ 1) << 1) | flipQ) * ks;
    out.kOff[3] = (((flipH ^ 1) << 1) | (flipQ ^ 1)) * ks;
}

__aicore__ static inline void PrefetchSwiz4Stages(
    __gm__ float* pA, __gm__ float* pB, const SwizTileCoords& tc,
    int32_t kDim, int32_t nDim, int32_t ks, int32_t bWidth, bool dualB)
{
    #pragma unroll
    for (int32_t s = 0; s < 4; ++s) {
        IssueNd2NzF32(SgCubeArena::SwizA1(s), pA + tc.kOff[s], tc.tm, ks, kDim, tc.tm);
        __cbuf__ float* bDst = dualB ? SgCubeArena::SwizDualB1(s) : SgCubeArena::SwizB1(s);
        IssueNd2NzF32(bDst, pB + static_cast<int64_t>(tc.kOff[s]) * nDim, ks, bWidth, nDim, ks);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(s);
    }
}

__aicore__ static inline void RunSwizSingleCompute(
    __gm__ float* pC, int32_t tm, int32_t ks, int32_t tn, int32_t nDim, bool waitFix)
{
    __cc__ float* l0C = SgCubeArena::L0C(0);
    for (int32_t s = 0; s < 4; ++s) {
        const int32_t slot = s & 1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(s);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
        LoadCaF32(SgCubeArena::L0A(slot), SgCubeArena::SwizA1(s), tm, ks, false);
        LoadCbF32(SgCubeArena::L0B(slot), SgCubeArena::SwizB1(s), ks, tn, false);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
        if (waitFix && s == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        }
        mad(l0C, SgCubeArena::L0A(slot), SgCubeArena::L0B(slot),
            static_cast<uint16_t>(tm), static_cast<uint16_t>(ks),
            static_cast<uint16_t>(tn), 0, false, 0, (s == 0));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    StoreFixpipeF32(pC, l0C, tn, tm, nDim, tm);
}

__aicore__ static inline void SyncSwizNextWave()
{
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
}

__aicore__ static inline void InitSwizFlags(int32_t ks, bool dual)
{
    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix_b((1ULL << 16) | static_cast<uint64_t>(ks));
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    if (dual) {
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    }
}

__aicore__ static inline void DrainSwizFlags(bool dual)
{
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    if (dual) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    }
}

__aicore__ static inline void RunSwizSingleCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t mnTiles = cfg.p0 * cfg.p1;
    const int32_t totalTiles = cfg.batch * mnTiles;
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t nBlk = static_cast<int32_t>(get_block_num());
    if (cid >= totalTiles || cfg.p0 <= 0 || cfg.p1 <= 0) {
        return;
    }
    const int32_t tn = SafeDiv32(cfg.n, cfg.p1);
    const int32_t ks = cfg.k >> 2;
    const int32_t q16 = SafeDiv32(cfg.m >> 4, cfg.p0);
    const int32_t r16 = (cfg.m >> 4) - q16 * cfg.p0;
    InitSwizFlags(ks, false);

    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    int32_t curFmatA = -1;
    for (int32_t wid = cid; wid < totalTiles; wid += nBlk) {
        SwizTileCoords tc{};
        DecodeSwizCoords(wid, mnTiles, cfg.p1, q16, r16, tn, ks, false, tc);
        if (tc.tm != curFmatA) {
            set_fmatrix((1ULL << 16) | static_cast<uint64_t>(tc.tm));
            curFmatA = tc.tm;
        }
        __gm__ float* pA = gmA + static_cast<int64_t>(tc.bId) * cfg.m * cfg.k + static_cast<int64_t>(tc.m0) * cfg.k;
        __gm__ float* pB = gmB + static_cast<int64_t>(tc.bId) * cfg.k * cfg.n + tc.n0;
        __gm__ float* pC = gmC + static_cast<int64_t>(tc.bId) * cfg.m * cfg.n +
                           static_cast<int64_t>(tc.m0) * cfg.n + tc.n0;
        PrefetchSwiz4Stages(pA, pB, tc, cfg.k, cfg.n, ks, tn, false);
        RunSwizSingleCompute(pC, tc.tm, ks, tn, cfg.n, true);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        if (wid + nBlk < totalTiles) {
            SyncSwizNextWave();
        }
    }
    DrainSwizFlags(false);
}

__aicore__ static inline void StepSwizDualStage(
    int32_t s, __gm__ float* pC, int32_t tm, int32_t ks, int32_t nDim)
{
    const int32_t slot = s & 1;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(s);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
    LoadCaF32(SgCubeArena::L0A(slot), SgCubeArena::SwizA1(s), tm, ks, false);
    LoadCbF32(SgCubeArena::L0B(0), SgCubeArena::SwizDualB1(s), ks, 128, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    LoadCbF32(SgCubeArena::L0B(1), SgCubeArena::SwizDualB1(s) + static_cast<int64_t>(ks) * 128, ks, 128, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    if (s == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    mad(SgCubeArena::L0C(0), SgCubeArena::L0A(slot), SgCubeArena::L0B(0),
        static_cast<uint16_t>(tm), static_cast<uint16_t>(ks), 128, 0, false, 0, (s == 0));
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
    if (s == 3) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        StoreFixpipeF32(pC, SgCubeArena::L0C(0), 128, tm, nDim, tm);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
    if (s == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    }
    mad(SgCubeArena::L0C(1), SgCubeArena::L0A(slot), SgCubeArena::L0B(1),
        static_cast<uint16_t>(tm), static_cast<uint16_t>(ks), 128, 0, false, 0, (s == 0));
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
    if (s == 3) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
        StoreFixpipeF32(pC + 128, SgCubeArena::L0C(1), 128, tm, nDim, tm);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    }
}

__aicore__ static inline void RunSwizDualCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t mnPairs = cfg.p0 * cfg.p1;
    const int32_t totalPairs = cfg.batch * mnPairs;
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t nBlk = static_cast<int32_t>(get_block_num());
    if (cid >= totalPairs || cfg.p0 <= 0 || cfg.p1 <= 0) {
        return;
    }
    const int32_t ks = cfg.k >> 2;
    const int32_t q16 = SafeDiv32(cfg.m >> 4, cfg.p0);
    const int32_t r16 = (cfg.m >> 4) - q16 * cfg.p0;
    InitSwizFlags(ks, true);

    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    int32_t curFmatA = -1;
    for (int32_t wid = cid; wid < totalPairs; wid += nBlk) {
        SwizTileCoords tc{};
        DecodeSwizCoords(wid, mnPairs, cfg.p1, q16, r16, 256, ks, true, tc);
        if (tc.tm != curFmatA) {
            set_fmatrix((1ULL << 16) | static_cast<uint64_t>(tc.tm));
            curFmatA = tc.tm;
        }
        __gm__ float* pA = gmA + static_cast<int64_t>(tc.bId) * cfg.m * cfg.k + static_cast<int64_t>(tc.m0) * cfg.k;
        __gm__ float* pB = gmB + static_cast<int64_t>(tc.bId) * cfg.k * cfg.n + tc.n0;
        __gm__ float* pC = gmC + static_cast<int64_t>(tc.bId) * cfg.m * cfg.n +
                           static_cast<int64_t>(tc.m0) * cfg.n + tc.n0;
        PrefetchSwiz4Stages(pA, pB, tc, cfg.k, cfg.n, ks, 256, true);
        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            StepSwizDualStage(s, pC, tc.tm, ks, cfg.n);
        }
        if (wid + nBlk < totalPairs) {
            SyncSwizNextWave();
        }
    }
    DrainSwizFlags(true);
}
#endif

}

#endif
