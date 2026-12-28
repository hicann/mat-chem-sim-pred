/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_SPLITK_H
#define KUNIT_SG_SPLITK_H

#include "kunit_sg_sram.h"

namespace sg_kunit {

#ifdef __DAV_C220_VEC__
__aicore__ static inline void RunSplitKZeroVec(GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t lane = static_cast<int32_t>(get_subblockid());
    if (lane == 0) {
        const int32_t cid = static_cast<int32_t>(get_block_idx());
        const int32_t numCores = static_cast<int32_t>(get_block_num());
        const int32_t totC = cfg.m * cfg.n;
        const int32_t baseCh = SafeDiv32(totC, numCores) & ~63;
        const int32_t nEx = (totC - baseCh * numCores) >> 6;
        const int32_t off = (cid < nEx) ? (cid * (baseCh + 64))
                                        : (nEx * (baseCh + 64) + (cid - nEx) * baseCh);
        const int32_t len = (cid < nEx) ? (baseCh + 64) : baseCh;
        if (len > 0) {
            __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
            __ubuf__ float* uZero = reinterpret_cast<__ubuf__ float*>(0ULL);
            const int32_t maxChunk = (len < 8192) ? len : 8192;
            float zeroVal = 0.0f;
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
            vector_dup(uZero, zeroVal, static_cast<uint8_t>((maxChunk + 63) >> 6), 1, 1, 8, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            for (int32_t pos = 0; pos < len; pos += 8192) {
                const int32_t cnt = (len - pos > 8192) ? 8192 : (len - pos);
                copy_ubuf_to_gm(gmC + off + pos, uZero, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
            }
        }
    }
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
    AscendC::CrossCoreWaitFlag(0);
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(1);
}
#endif

#ifdef __DAV_C220_CUBE__
__aicore__ static inline void PrefetchSplitKSingle(
    int32_t slot, __gm__ float* gmA, __gm__ float* gmB,
    const SgKernelCfg& cfg, int32_t kOff)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    IssueNd2NzF32(SgCubeArena::GenA1(slot), gmA + kOff, cfg.m, cfg.ks, cfg.k, cfg.m);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    IssueNd2NzF32(SgCubeArena::GenB1(slot), gmB + static_cast<int64_t>(kOff) * cfg.n, cfg.ks, cfg.n, cfg.n, cfg.ks);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + slot);
}

__aicore__ static inline void RunSplitKSingleLoop(
    __gm__ float* gmA, __gm__ float* gmB, const SgKernelCfg& cfg, int32_t kStart, int32_t kCnt)
{
    PrefetchSplitKSingle(0, gmA, gmB, cfg, kStart * cfg.ks);
    #pragma clang loop unroll(disable)
    for (int32_t s = 0; s < kCnt; ++s) {
        const int32_t cur = s & 1;
        if (s + 1 < kCnt) {
            PrefetchSplitKSingle(cur ^ 1, gmA, gmB, cfg, (kStart + s + 1) * cfg.ks);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(cur);
        LoadCaF32(SgCubeArena::L0A(cur), SgCubeArena::GenA1(cur), cfg.m, cfg.ks, false);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + cur);
        LoadCbF32(SgCubeArena::L0B(cur), SgCubeArena::GenB1(cur), cfg.ks, cfg.n, false);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(cur);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(cur);
        mad(SgCubeArena::L0C(0), SgCubeArena::L0A(cur), SgCubeArena::L0B(cur),
            static_cast<uint16_t>(cfg.m), static_cast<uint16_t>(cfg.ks),
            static_cast<uint16_t>(cfg.n), 0, false, 0, (s == 0));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(cur);
    }
}

__aicore__ static inline void RunSplitKSingleCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t numCores = static_cast<int32_t>(get_block_num());
    const int32_t totalBlks = SafeDiv32(cfg.k, cfg.ks);
    const int32_t q = SafeDiv32(totalBlks, numCores);
    const int32_t r = totalBlks - q * numCores;
    const int32_t kStart = cid * q + ((cid < r) ? cid : r);
    const int32_t kCnt = q + ((cid < r) ? 1 : 0);
    if (kCnt <= 0) {
        AscendC::CrossCoreWaitFlag(1);
        return;
    }
    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix((1ULL << 16) | static_cast<uint64_t>(cfg.m));
    set_fmatrix_b((1ULL << 16) | static_cast<uint64_t>(cfg.ks));
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    RunSplitKSingleLoop(
        reinterpret_cast<__gm__ float*>(rawA), reinterpret_cast<__gm__ float*>(rawB), cfg, kStart, kCnt);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);

    AscendC::CrossCoreWaitFlag(1);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    set_atomic_f32();
    set_atomic_add();
    StoreFixpipeF32(reinterpret_cast<__gm__ float*>(rawC), SgCubeArena::L0C(0), cfg.n, cfg.m, cfg.n, cfg.m);
    set_atomic_none();
}

struct SplitKDualWork {
    int32_t m0;
    int32_t n0;
    int32_t kStart;
    int32_t kCnt;
    bool swapLR;
    bool active;
};

__aicore__ static inline SplitKDualWork BuildSplitKDualWork(
    const SgKernelCfg& cfg, int32_t cid, int32_t numCores)
{
    SplitKDualWork w{};
    const int32_t cpd = numCores >> 1;
    const int32_t die = (cid >= cpd) ? 1 : 0;
    const int32_t loc = (cid >= cpd) ? (cid - cpd) : cid;
    const int32_t nNP = cfg.n >> 8;
    const int32_t mnPairs = (cfg.m >> 7) * nNP;
    const int32_t perPairDie = SafeDiv32(cpd, mnPairs);
    if (perPairDie <= 0 || nNP <= 0) {
        return w;
    }
    const int32_t pairIdx = SafeDiv32(loc, perPairDie);
    const int32_t lane = loc - pairIdx * perPairDie;
    w.m0 = SafeDiv32(pairIdx, nNP) << 7;
    w.n0 = SafeMod32(pairIdx, nNP) << 8;
    const int32_t totalBlks = cfg.k >> 6;
    int32_t d0Blks = (totalBlks * 11) >> 4;
    if (d0Blks < perPairDie) {
        d0Blks = perPairDie;
    }
    if (d0Blks > totalBlks - perPairDie) {
        d0Blks = totalBlks - perPairDie;
    }
    const int32_t blkPool = (die == 0) ? d0Blks : (totalBlks - d0Blks);
    const int32_t q = SafeDiv32(blkPool, perPairDie);
    const int32_t r = blkPool - q * perPairDie;
    w.kStart = ((die == 0) ? 0 : d0Blks) + lane * q + ((lane < r) ? lane : r);
    w.kCnt = q + ((lane < r) ? 1 : 0);
    w.swapLR = ((lane + die) & 1) != 0;
    w.active = (pairIdx < mnPairs) && (w.kCnt > 0);
    return w;
}

__aicore__ static inline void PrefetchSplitKDual(
    int32_t slot, __gm__ float* gmA, __gm__ float* gmB,
    const SgKernelCfg& cfg, const SplitKDualWork& w, int32_t k0)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    IssueNd2NzF32(SgCubeArena::ReuseA1(slot), gmA + static_cast<int64_t>(w.m0) * cfg.k + k0, 128, 64, cfg.k, 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    IssueNd2NzF32(SgCubeArena::ReuseB1(slot), gmB + static_cast<int64_t>(k0) * cfg.n + w.n0, 64, 256, cfg.n, 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + slot);
}

__aicore__ static inline void StepSplitKDual(
    int32_t cur, bool isFirst, bool isLast,
    const SplitKDualWork& w, __gm__ float* gmRow, int32_t nDim)
{
    const int32_t bOff0 = w.swapLR ? 8192 : 0;
    const int32_t bOff1 = w.swapLR ? 0 : 8192;
    const int32_t cOff0 = w.swapLR ? 128 : 0;
    const int32_t cOff1 = w.swapLR ? 0 : 128;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(cur);
    LoadCaF32(SgCubeArena::L0A(cur), SgCubeArena::ReuseA1(cur), 128, 64, false);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + cur);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
    LoadCbF32(SgCubeArena::L0B(0), SgCubeArena::ReuseB1(cur) + bOff0, 64, 128, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    LoadCbF32(SgCubeArena::L0B(1), SgCubeArena::ReuseB1(cur) + bOff1, 64, 128, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(cur);

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    mad(SgCubeArena::L0C(0), SgCubeArena::L0A(cur), SgCubeArena::L0B(0), 128, 64, 128, 0, false, 0, isFirst);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
    if (isLast) {
        AscendC::CrossCoreWaitFlag(1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        set_atomic_f32();
        set_atomic_add();
        StoreFixpipeF32(gmRow + cOff0, SgCubeArena::L0C(0), 128, 128, nDim, 128);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
    mad(SgCubeArena::L0C(1), SgCubeArena::L0A(cur), SgCubeArena::L0B(1), 128, 64, 128, 0, false, 0, isFirst);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(cur);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
    if (isLast) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
        StoreFixpipeF32(gmRow + cOff1, SgCubeArena::L0C(1), 128, 128, nDim, 128);
        set_atomic_none();
    }
}

__aicore__ static inline void RunSplitKDualCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, const SgKernelCfg& cfg)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t numCores = static_cast<int32_t>(get_block_num());
    const SplitKDualWork w = BuildSplitKDualWork(cfg, cid, numCores);
    if (!w.active) {
        AscendC::CrossCoreWaitFlag(1);
        return;
    }
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmRow = reinterpret_cast<__gm__ float*>(rawC) + static_cast<int64_t>(w.m0) * cfg.n + w.n0;

    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix((1ULL << 16) | 128ULL);
    set_fmatrix_b((1ULL << 16) | 64ULL);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
    PrefetchSplitKDual(0, gmA, gmB, cfg, w, w.kStart << 6);

    #pragma clang loop unroll(disable)
    for (int32_t s = 0; s < w.kCnt; ++s) {
        const int32_t cur = s & 1;
        const bool isLast = (s + 1 == w.kCnt);
        if (!isLast) {
            PrefetchSplitKDual(cur ^ 1, gmA, gmB, cfg, w, (w.kStart + s + 1) << 6);
        }
        StepSplitKDual(cur, (s == 0), isLast, w, gmRow, cfg.n);
    }
    DrainDualPipeFlags();
}
#endif

}

#endif
