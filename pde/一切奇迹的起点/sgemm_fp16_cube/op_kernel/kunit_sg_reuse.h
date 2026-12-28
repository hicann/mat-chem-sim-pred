/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_REUSE_H
#define KUNIT_SG_REUSE_H

#include "kunit_sg_sram.h"

namespace sg_kunit {

#ifdef __DAV_C220_CUBE__
struct ReuseWaveDesc {
    int32_t bId;
    int32_t m0;
    int32_t tm;
    int32_t n0;
    int32_t kRot;
    int32_t swapLR;
};

struct ReuseGridMeta {
    int32_t mStrips;
    int32_t nPairs;
    int32_t mnPairs;
    int32_t q16;
    int32_t r16;
    int32_t kSteps;
    bool flipWaves;
};

__aicore__ static inline void DecodeReuseWave(
    int32_t wid, int32_t waveIdx, const ReuseGridMeta& g, ReuseWaveDesc& out)
{
    out.bId = SafeDiv32(wid, g.mnPairs);
    const int32_t rem = wid - out.bId * g.mnPairs;
    const int32_t rawM = SafeDiv32(rem, g.nPairs);
    const int32_t nP = rem - rawM * g.nPairs;
    const int32_t mS = (g.flipWaves && ((waveIdx & 1) != 0)) ? (g.mStrips - 1 - rawM) : rawM;
    out.tm = (g.q16 + ((mS < g.r16) ? 1 : 0)) << 4;
    out.m0 = (mS * g.q16 + ((mS < g.r16) ? mS : g.r16)) << 4;
    out.n0 = nP * 256;
    out.kRot = SafeMod32(mS ^ nP, g.kSteps);
    out.swapLR = mS & 1;
}

__aicore__ static inline void LoadReuseSlot(
    int32_t slot, __gm__ float* gmA, __gm__ float* gmB,
    const SgKernelCfg& cfg, const ReuseWaveDesc& d, int32_t k0)
{
    __gm__ float* pA = gmA + static_cast<int64_t>(d.bId) * cfg.m * cfg.k + static_cast<int64_t>(d.m0) * cfg.k + k0;
    __gm__ float* pB = gmB + static_cast<int64_t>(d.bId) * cfg.k * cfg.n + static_cast<int64_t>(k0) * cfg.n + d.n0;
    IssueNd2NzF32(SgCubeArena::ReuseA1(slot), pA, d.tm, 64, cfg.k, d.tm);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    IssueNd2NzF32(SgCubeArena::ReuseB1(slot), pB, 64, 256, cfg.n, 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + slot);
}

__aicore__ static inline void LoadReuseL0(int32_t cur, const ReuseWaveDesc& d)
{
    const int32_t bOff0 = d.swapLR ? 8192 : 0;
    const int32_t bOff1 = d.swapLR ? 0 : 8192;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(cur);
    LoadCaF32(SgCubeArena::L0A(cur), SgCubeArena::ReuseA1(cur), d.tm, 64, false);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + cur);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
    LoadCbF32(SgCubeArena::L0B(0), SgCubeArena::ReuseB1(cur) + bOff0, 64, 128, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    LoadCbF32(SgCubeArena::L0B(1), SgCubeArena::ReuseB1(cur) + bOff1, 64, 128, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(cur);
}

__aicore__ static inline void StepReusePipe(
    int32_t cur, bool isFirst, bool isLast,
    const ReuseWaveDesc& d, __gm__ float* gmRow, int32_t nDim)
{
    LoadReuseL0(cur, d);
    const int32_t cOff0 = d.swapLR ? 128 : 0;
    const int32_t cOff1 = d.swapLR ? 0 : 128;

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    if (isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    mad(SgCubeArena::L0C(0), SgCubeArena::L0A(cur), SgCubeArena::L0B(0),
        static_cast<uint16_t>(d.tm), 64, 128, 0, false, 0, isFirst);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
    if (isLast) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        StoreFixpipeF32(gmRow + cOff0, SgCubeArena::L0C(0), 128, d.tm, nDim, d.tm);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
    if (isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    }
    mad(SgCubeArena::L0C(1), SgCubeArena::L0A(cur), SgCubeArena::L0B(1),
        static_cast<uint16_t>(d.tm), 64, 128, 0, false, 0, isFirst);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(cur);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
    if (isLast) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
        StoreFixpipeF32(gmRow + cOff1, SgCubeArena::L0C(1), 128, d.tm, nDim, d.tm);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    }
}

__aicore__ static inline void InitReuseFlags()
{
    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix_b((1ULL << 16) | 64ULL);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
}

__aicore__ static inline void RunReuseKChain(
    __gm__ float* gmA, __gm__ float* gmB, __gm__ float* gmRow,
    const SgKernelCfg& cfg, const ReuseGridMeta& gm,
    const ReuseWaveDesc& curD, const ReuseWaveDesc& nxtD, bool hasNext, int32_t& ring)
{
    #pragma clang loop unroll(disable)
    for (int32_t s = 0; s < gm.kSteps; ++s) {
        const int32_t nxt = ring ^ 1;
        const bool isLast = (s + 1 == gm.kSteps);
        if (!isLast || hasNext) {
            const ReuseWaveDesc& pf = isLast ? nxtD : curD;
            const int32_t pfK = isLast ? nxtD.kRot : SafeMod32(s + 1 + curD.kRot, gm.kSteps);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nxt);
            LoadReuseSlot(nxt, gmA, gmB, cfg, pf, pfK * 64);
        }
        StepReusePipe(ring, (s == 0), isLast, curD, gmRow, cfg.n);
        ring = nxt;
    }
}

__aicore__ static inline void SyncReuseFmatrix(int32_t tm, int32_t waveIdx, int32_t& curFmatA)
{
    if (tm != curFmatA) {
        if (waveIdx > 0) {
            set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        }
        set_fmatrix((1ULL << 16) | static_cast<uint64_t>(tm));
        curFmatA = tm;
    }
}

__aicore__ static inline void RunReuseWaveCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t nBlk = static_cast<int32_t>(get_block_num());
    const int32_t mnPairs = cfg.p0 * cfg.p1;
    const int32_t totalPairs = cfg.batch * mnPairs;
    if (cid >= totalPairs || cfg.p0 <= 0 || cfg.p1 <= 0) {
        return;
    }
    const int32_t q16 = SafeDiv32(cfg.m >> 4, cfg.p0);
    const ReuseGridMeta gm{
        cfg.p0, cfg.p1, mnPairs, q16, (cfg.m >> 4) - q16 * cfg.p0, cfg.k >> 6, (SafeMod32(nBlk, mnPairs) == 0)
    };
    InitReuseFlags();
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    ReuseWaveDesc curD{};
    DecodeReuseWave(cid, 0, gm, curD);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    LoadReuseSlot(0, gmA, gmB, cfg, curD, curD.kRot * 64);

    int32_t ring = 0;
    int32_t curFmatA = -1;
    int32_t waveIdx = 0;
    for (int32_t wid = cid; wid < totalPairs; wid += nBlk, ++waveIdx) {
        const bool hasNext = (wid + nBlk) < totalPairs;
        ReuseWaveDesc nxtD{};
        if (hasNext) {
            DecodeReuseWave(wid + nBlk, waveIdx + 1, gm, nxtD);
        }
        SyncReuseFmatrix(curD.tm, waveIdx, curFmatA);
        __gm__ float* gmRow = gmC + static_cast<int64_t>(curD.bId) * cfg.m * cfg.n +
                              static_cast<int64_t>(curD.m0) * cfg.n + curD.n0;
        RunReuseKChain(gmA, gmB, gmRow, cfg, gm, curD, nxtD, hasNext, ring);
        curD = nxtD;
    }
    DrainDualPipeFlags();
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
}

__aicore__ static inline void LoadGeneralSlot(
    int32_t sl, __gm__ float* gmA, __gm__ float* gmB,
    const SgKernelCfg& cfg, int32_t bId, int32_t m0, int32_t n0, int32_t k0)
{
    const bool tA = (cfg.trFlags & 1U) != 0U;
    const bool tB = (cfg.trFlags & 2U) != 0U;
    const int32_t tm = cfg.p0;
    const int32_t tn = cfg.p1;
    const int32_t ks = cfg.ks;
    const int64_t aOff = static_cast<int64_t>(bId) * cfg.m * cfg.k +
                         (tA ? (static_cast<int64_t>(k0) * cfg.m + m0) : (static_cast<int64_t>(m0) * cfg.k + k0));
    IssueNd2NzF32(SgCubeArena::GenA1(sl), gmA + aOff, tA ? ks : tm, tA ? tm : ks, tA ? cfg.m : cfg.k, tA ? ks : tm);
    const int64_t bOff = static_cast<int64_t>(bId) * cfg.k * cfg.n +
                         (tB ? (static_cast<int64_t>(n0) * cfg.k + k0) : (static_cast<int64_t>(k0) * cfg.n + n0));
    IssueNd2NzF32(SgCubeArena::GenB1(sl), gmB + bOff, tB ? tn : ks, tB ? ks : tn, tB ? cfg.k : cfg.n, tB ? tn : ks);
}

struct GenTilePos {
    int32_t bId;
    int32_t m0;
    int32_t n0;
};

__aicore__ static inline GenTilePos DecodeGeneralTile(
    int32_t wid, int32_t mnTiles, int32_t nTiles, int32_t tm, int32_t tn)
{
    GenTilePos pos{};
    pos.bId = SafeDiv32(wid, mnTiles);
    const int32_t rem = wid - pos.bId * mnTiles;
    pos.m0 = SafeDiv32(rem, nTiles) * tm;
    pos.n0 = SafeMod32(rem, nTiles) * tn;
    return pos;
}

__aicore__ static inline void InitGeneralPipe(const SgKernelCfg& cfg)
{
    const bool tA = (cfg.trFlags & 1U) != 0U;
    const bool tB = (cfg.trFlags & 2U) != 0U;
    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix((1ULL << 16) | static_cast<uint64_t>(tA ? cfg.ks : cfg.p0));
    if (!tB) {
        set_fmatrix_b((1ULL << 16) | static_cast<uint64_t>(cfg.ks));
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
}

__aicore__ static inline void RunGeneralTileKLoop(
    __gm__ float* gmA, __gm__ float* gmB, __gm__ float* gmC,
    const SgKernelCfg& cfg, const GenTilePos& curP, const GenTilePos& nxtP,
    bool hasNext, int32_t kSteps, int32_t& ring)
{
    const bool tA = (cfg.trFlags & 1U) != 0U;
    const bool tB = (cfg.trFlags & 2U) != 0U;
    #pragma clang loop unroll(disable)
    for (int32_t s = 0; s < kSteps; ++s) {
        const int32_t cur = ring;
        const int32_t nxt = cur ^ 1;
        const bool lastK = (s + 1 == kSteps);
        if (!lastK || hasNext) {
            const GenTilePos& pf = lastK ? nxtP : curP;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nxt);
            LoadGeneralSlot(nxt, gmA, gmB, cfg, pf.bId, pf.m0, pf.n0, lastK ? 0 : ((s + 1) * cfg.ks));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nxt);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(cur);
        LoadCaF32(SgCubeArena::L0A(cur), SgCubeArena::GenA1(cur), cfg.p0, cfg.ks, tA);
        LoadCbF32(SgCubeArena::L0B(cur), SgCubeArena::GenB1(cur), cfg.ks, cfg.p1, tB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(cur);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(cur);
        if (s == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        }
        mad(SgCubeArena::L0C(0), SgCubeArena::L0A(cur), SgCubeArena::L0B(cur),
            static_cast<uint16_t>(cfg.p0), static_cast<uint16_t>(cfg.ks),
            static_cast<uint16_t>(cfg.p1), 0, false, 0, (s == 0));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(cur);
        ring = nxt;
    }
    __gm__ float* dst = gmC + static_cast<int64_t>(curP.bId) * cfg.m * cfg.n +
                        static_cast<int64_t>(curP.m0) * cfg.n + curP.n0;
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    StoreFixpipeF32(dst, SgCubeArena::L0C(0), cfg.p1, cfg.p0, cfg.n, cfg.p0);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
}

__aicore__ static inline void RunGeneralTiledCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    if (cfg.p0 <= 0 || cfg.p1 <= 0 || cfg.ks <= 0) {
        return;
    }
    const int32_t nTiles = SafeDiv32(cfg.n, cfg.p1);
    const int32_t mnTiles = SafeDiv32(cfg.m, cfg.p0) * nTiles;
    const int32_t totalTiles = cfg.batch * mnTiles;
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t nBlk = static_cast<int32_t>(get_block_num());
    if (cid >= totalTiles || nTiles <= 0 || mnTiles <= 0) {
        return;
    }
    InitGeneralPipe(cfg);
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    const int32_t kSteps = SafeDiv32(cfg.k, cfg.ks);
    GenTilePos curP = DecodeGeneralTile(cid, mnTiles, nTiles, cfg.p0, cfg.p1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    LoadGeneralSlot(0, gmA, gmB, cfg, curP.bId, curP.m0, curP.n0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);

    int32_t ring = 0;
    for (int32_t wid = cid; wid < totalTiles; wid += nBlk) {
        const bool hasNext = (wid + nBlk) < totalTiles;
        GenTilePos nxtP{};
        if (hasNext) {
            nxtP = DecodeGeneralTile(wid + nBlk, mnTiles, nTiles, cfg.p0, cfg.p1);
        }
        RunGeneralTileKLoop(gmA, gmB, gmC, cfg, curP, nxtP, hasNext, kSteps, ring);
        curP = nxtP;
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
}
#endif

}

#endif
