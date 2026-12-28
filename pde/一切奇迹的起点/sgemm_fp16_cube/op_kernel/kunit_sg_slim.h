/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_SLIM_H
#define KUNIT_SG_SLIM_H

#include "kunit_sg_sram.h"

namespace sg_kunit {

#ifdef __DAV_C220_VEC__
__aicore__ static inline void BuildSlimGatherTable(
    __ubuf__ uint32_t* uOff, __ubuf__ int32_t* uOffI, __ubuf__ int32_t* uRowInc, int32_t nDim)
{
    constexpr int32_t kNPad = 32;
    for (int32_t c = 0; c < kNPad; ++c) {
        const int32_t incVal = (c < nDim) ? (nDim * 4) : 0;
        uOff[c] = (c < nDim) ? static_cast<uint32_t>(c * 4) : static_cast<uint32_t>(3840 + (c & 7) * 4);
        uRowInc[c] = incVal;
        uRowInc[c + kNPad] = incVal;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadd(uOffI + 32, uOffI, uRowInc, 1, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    vadd(uRowInc, uRowInc, uRowInc, 1, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    int32_t curRows = 2;
    for (int32_t d = 0; d < 5; ++d) {
        vadd(uOffI + curRows * kNPad, uOffI, uRowInc,
             static_cast<uint8_t>(curRows >> 1), 1, 1, 1, 8, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        if (d < 4) {
            vadd(uRowInc, uRowInc, uRowInc, 1, 1, 1, 1, 8, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
        curRows <<= 1;
    }
}

__aicore__ static inline void InitSlimPadState(
    __gm__ float* gmB, int32_t nDim, int32_t myK0, int32_t myKLen)
{
    __ubuf__ float* uRaw0 = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* uRaw1 = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ uint32_t* uOff = reinterpret_cast<__ubuf__ uint32_t*>(8192ULL);
    __ubuf__ int32_t* uOffI = reinterpret_cast<__ubuf__ int32_t*>(8192ULL);
    __ubuf__ int32_t* uRowInc = reinterpret_cast<__ubuf__ int32_t*>(16384ULL);
    float zeroVal = 0.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(uRaw0 + 960, zeroVal, 1, 1, 1, 8, 8);
    vector_dup(uRaw1 + 960, zeroVal, 1, 1, 1, 8, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
    const int32_t cnt0 = (myKLen > 64) ? 64 : myKLen;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    copy_gm_to_ubuf(uRaw0, gmB + static_cast<int64_t>(myK0) * nDim,
        0, 1, static_cast<uint16_t>((cnt0 * nDim) >> 3), 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    BuildSlimGatherTable(uOff, uOffI, uRowInc, nDim);
}

__aicore__ static inline void RunSlimPadStream(
    __gm__ float* gmB, __gm__ float* wsBatch, int32_t nDim, int32_t myK0, int32_t myKLen)
{
    constexpr int32_t kNPad = 32;
    __ubuf__ float* uRaw[2] = {
        reinterpret_cast<__ubuf__ float*>(0ULL), reinterpret_cast<__ubuf__ float*>(4096ULL)
    };
    __ubuf__ uint32_t* uOff = reinterpret_cast<__ubuf__ uint32_t*>(8192ULL);
    __ubuf__ float* uOut[2] = {
        reinterpret_cast<__ubuf__ float*>(24576ULL), reinterpret_cast<__ubuf__ float*>(32768ULL)
    };
    InitSlimPadState(gmB, nDim, myK0, myKLen);

    const int32_t nChunks = (myKLen + 63) >> 6;
    for (int32_t ch = 0; ch < nChunks; ++ch) {
        const int32_t cur = ch & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t off = ch << 6;
        const int32_t cnt = (myKLen - off > 64) ? 64 : (myKLen - off);
        if (ch + 1 < nChunks) {
            const int32_t noff = (ch + 1) << 6;
            const int32_t ncnt = (myKLen - noff > 64) ? 64 : (myKLen - noff);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
            copy_gm_to_ubuf(uRaw[nxt], gmB + static_cast<int64_t>(myK0 + noff) * nDim,
                0, 1, static_cast<uint16_t>((ncnt * nDim) >> 3), 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(cur);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(uOut[cur]), uOff, cur ? 4096U : 0U, 8,
                static_cast<uint8_t>((cnt * kNPad) >> 6));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cur);
        copy_ubuf_to_gm(wsBatch + static_cast<int64_t>(myK0 + off) * kNPad, uOut[cur],
            0, 1, static_cast<uint16_t>((cnt * kNPad) >> 3), 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(cur);
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
}

__aicore__ static inline void RunSlimRhsVec(GM_ADDR rawB, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    const int32_t gM = cfg.p0;
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const bool active = (gM > 0) && (cid < cfg.batch * gM);
    const int32_t bId = active ? SafeDiv32(cid, gM) : 0;
    const int32_t mi = active ? (cid - bId * gM) : 0;
    const int32_t lane = static_cast<int32_t>(get_subblockid());
    const int32_t aivPerB = gM << 1;
    const int32_t locAiv = (mi << 1) + lane;
    const int32_t k8 = cfg.k >> 3;
    const int32_t q8 = SafeDiv32(k8, aivPerB);
    const int32_t r8 = k8 - q8 * aivPerB;
    const int32_t myK0 = (locAiv * q8 + ((locAiv < r8) ? locAiv : r8)) << 3;
    const int32_t myKLen = active ? ((q8 + ((locAiv < r8) ? 1 : 0)) << 3) : 0;
    if (myKLen > 0) {
        __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB) + static_cast<int64_t>(bId) * cfg.k * cfg.n;
        __gm__ float* wsBatch = reinterpret_cast<__gm__ float*>(rawWs) + static_cast<int64_t>(bId) * cfg.k * 32;
        RunSlimPadStream(gmB, wsBatch, cfg.n, myK0, myKLen);
    }
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
    AscendC::CrossCoreWaitFlag(0);
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(1);
}
#endif

#ifdef __DAV_C220_CUBE__
__aicore__ static inline void RunSlimCubeLoop(
    __gm__ float* wsBatch, int32_t mPad, int32_t kDim)
{
    constexpr int32_t kStep = 128;
    constexpr int32_t kNPad = 32;
    const int32_t nSteps = (kDim + kStep - 1) / kStep;
    const int32_t k0Len = (kDim > kStep) ? kStep : kDim;
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    IssueNd2NzF32(SgCubeArena::SlimB1(0), wsBatch, k0Len, kNPad, kNPad, k0Len);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);

    int32_t curFmatB = kStep;
    for (int32_t step = 0; step < nSteps; ++step) {
        const int32_t cur = step & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t k0 = step * kStep;
        const int32_t kLen = (kDim - k0 > kStep) ? kStep : (kDim - k0);
        if (step + 1 < nSteps) {
            const int32_t nk0 = (step + 1) * kStep;
            const int32_t nkLen = (kDim - nk0 > kStep) ? kStep : (kDim - nk0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nxt);
            IssueNd2NzF32(SgCubeArena::SlimB1(nxt), wsBatch + static_cast<int64_t>(nk0) * kNPad,
                nkLen, kNPad, kNPad, nkLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nxt);
        }
        if (step == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(cur);
        if (kLen != curFmatB) {
            set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
            set_fmatrix_b((1ULL << 16) | static_cast<uint64_t>(kLen));
            curFmatB = kLen;
        }
        LoadCaF32(SgCubeArena::L0A(cur), SgCubeArena::SlimA1() + static_cast<int64_t>(k0) * mPad, mPad, kLen, false);
        LoadCbF32(SgCubeArena::L0B(cur), SgCubeArena::SlimB1(cur), kLen, kNPad, false);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(cur);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(cur);
        mad(SgCubeArena::L0C(0), SgCubeArena::L0A(cur), SgCubeArena::L0B(cur),
            static_cast<uint16_t>(mPad), static_cast<uint16_t>(kLen), kNPad, 0, false, 0, (step == 0));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(cur);
    }
}

__aicore__ static inline void RunSlimRhsCube(
    GM_ADDR rawA, GM_ADDR rawC, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    const int32_t gM = cfg.p0;
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    if (gM <= 0 || cid >= cfg.batch * gM) {
        AscendC::CrossCoreWaitFlag(1);
        return;
    }
    const int32_t bId = SafeDiv32(cid, gM);
    const int32_t mi = cid - bId * gM;
    const int32_t qM = SafeDiv32(cfg.m, gM);
    const int32_t rM = cfg.m - qM * gM;
    const int32_t mBeg = mi * qM + ((mi < rM) ? mi : rM);
    const int32_t mLen = qM + ((mi < rM) ? 1 : 0);
    if (mLen <= 0) {
        AscendC::CrossCoreWaitFlag(1);
        return;
    }
    const int32_t mPad = (mLen + 15) & ~15;
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA) +
                        static_cast<int64_t>(bId) * cfg.m * cfg.k + static_cast<int64_t>(mBeg) * cfg.k;
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC) +
                        static_cast<int64_t>(bId) * cfg.m * cfg.n + static_cast<int64_t>(mBeg) * cfg.n;
    __gm__ float* wsBatch = reinterpret_cast<__gm__ float*>(rawWs) + static_cast<int64_t>(bId) * cfg.k * 32;

    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_fmatrix((1ULL << 16) | static_cast<uint64_t>(mPad));
    set_fmatrix_b((1ULL << 16) | 128ULL);
    IssueNd2NzF32(SgCubeArena::SlimA1(), gmA, mLen, cfg.k, cfg.k, mPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2);
    AscendC::CrossCoreWaitFlag(1);

    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
    RunSlimCubeLoop(wsBatch, mPad, cfg.k);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    StoreFixpipeF32(gmC, SgCubeArena::L0C(0), cfg.n, mLen, cfg.n, mPad);
}
#endif

}

#endif
