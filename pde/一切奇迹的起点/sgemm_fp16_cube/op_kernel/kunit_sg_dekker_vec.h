/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_DEKKER_VEC_H
#define KUNIT_SG_DEKKER_VEC_H

#include "kunit_sg_types.h"

namespace sg_kunit {

#ifdef __DAV_C220_VEC__
struct DekkerScaleState {
    bool doA;
    bool doB;
    float gainA;
    float gainB;
    float invScale;
};

struct DekkerVecLayout {
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t nSub;
    int32_t gShift;
    int32_t gMask;
    int32_t myRows;
    int32_t rBeg;
    int32_t panIdx;
    bool activeA;
    bool activeB;
    uint16_t aGap;
    uint16_t bGap;
    int64_t aSliceEl;
    int64_t bPanEl;
    int64_t perSliceEl;
};

__aicore__ static inline void QuantizeSplitF32ToFp16Pair(
    __ubuf__ float* uSrc, __ubuf__ float* uWork,
    __ubuf__ half* uHi, __ubuf__ half* uLo,
    __gm__ half* dstHi, __gm__ half* dstLo,
    int32_t elems, bool useGain, float gain, int32_t relSlot)
{
    const uint8_t rep64 = static_cast<uint8_t>((elems + 63) >> 6);
    const uint16_t blks16 = static_cast<uint16_t>(elems >> 4);
    float gainVal = gain;
    if (useGain) {
        vmuls(uSrc, uSrc, gainVal, rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }
    vconv_f322f16(uHi, uSrc, rep64, 1, 1, 4, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    copy_ubuf_to_gm(dstHi, uHi, 0, 1, blks16, 0, 0);

    AscendC::PipeBarrier<PIPE_V>();
    vconv_f162f32(uWork, uHi, rep64, 1, 1, 8, 4);
    AscendC::PipeBarrier<PIPE_V>();
    vsub(uWork, uSrc, uWork, rep64, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vconv_f322f16(uLo, uWork, rep64, 1, 1, 4, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(relSlot);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
    copy_ubuf_to_gm(dstLo, uLo, 0, 1, blks16, 0, 0);
}

__aicore__ static inline void ProbeDekkerScales(
    __ubuf__ float* uProbe, int32_t sA, int32_t sB, DekkerScaleState& st)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    vabs(uProbe, uProbe, 1, 1, 1, 8, 8);
    vabs(uProbe + 64, uProbe + 64, 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vcmax(uProbe + 128, uProbe, 1, 1, 1, 8, ONLY_VALUE);
    vcmax(uProbe + 192, uProbe + 64, 1, 1, 1, 8, ONLY_VALUE);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(3);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(3);
    const uint32_t eA = (FloatToBits(uProbe[128]) >> 23U) & 0xFFU;
    const uint32_t eB = (FloatToBits(uProbe[192]) >> 23U) & 0xFFU;
    const bool expA = (eA != 0U) && (eA <= 117U || eA >= 142U);
    const bool expB = (eB != 0U) && (eB <= 117U || eB >= 142U);
    st.doA = (sA != 0) && expA;
    st.doB = (sB != 0) && expB;
    const int32_t pA = st.doA ? sA : 0;
    const int32_t pB = st.doB ? sB : 0;
    if (st.doA) {
        st.gainA = Pow2ScaleF32(pA);
    }
    if (st.doB) {
        st.gainB = Pow2ScaleF32(pB);
    }
    if (st.doA || st.doB) {
        st.invScale = Pow2ScaleF32(-(pA + pB));
    }
}

__aicore__ static inline void RescaleDekkerOutput(
    __gm__ float* gmC, __ubuf__ float* uBuf,
    int32_t m, int32_t n, int32_t cid, int32_t numCores, float invScale)
{
    const int64_t totC = static_cast<int64_t>(m) * n;
    const int64_t perCore = (SafeDiv64(totC, numCores) + 63LL) & ~63LL;
    const int64_t beg = static_cast<int64_t>(cid) * perCore;
    const int64_t end = (beg + perCore < totC) ? (beg + perCore) : totC;
    float scaleVal = invScale;
    for (int64_t pos = beg; pos < end; pos += 4096) {
        const int32_t cnt = static_cast<int32_t>((end - pos > 4096) ? 4096 : (end - pos));
        copy_gm_to_ubuf(uBuf, gmC + pos, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        vmuls(uBuf, uBuf, scaleVal, static_cast<uint8_t>((cnt + 63) >> 6), 1, 1, 8, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        copy_ubuf_to_gm(gmC + pos, uBuf, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

__aicore__ static inline void PrefetchDekkerSliceVec(
    __ubuf__ float* uDst, __gm__ float* gmA, __gm__ float* gmB,
    const DekkerVecLayout& lay, int32_t sliceIdx, int32_t slot)
{
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
    if (lay.activeA) {
        const int64_t off = static_cast<int64_t>(lay.rBeg) * lay.k + static_cast<int64_t>(sliceIdx) * 64;
        copy_gm_to_ubuf(uDst, gmA + off, 0, static_cast<uint16_t>(lay.myRows), 8, lay.aGap, 0);
    } else if (lay.activeB) {
        const int64_t off = static_cast<int64_t>(sliceIdx * 64) * lay.n + lay.panIdx * 128;
        copy_gm_to_ubuf(uDst, gmB + off, 0, 64, 16, lay.bGap, 0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
}

__aicore__ static inline void SyncDekkerVecGroup(int32_t sl, int32_t gShift, int32_t gMask)
{
    if ((sl & gMask) == gMask) {
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
        AscendC::CrossCoreWaitFlag(0);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(1 + ((sl >> gShift) & 1)));
    }
}

__aicore__ static inline void RunDekkerVecIdleLane(int32_t nSub, int32_t gShift, int32_t gMask, bool hasScale)
{
    for (int32_t sl = 0; sl < nSub; ++sl) {
        SyncDekkerVecGroup(sl, gShift, gMask);
    }
    if (hasScale) {
        AscendC::CrossCoreWaitFlag(3);
    }
}

__aicore__ static inline DekkerVecLayout BuildDekkerVecLayout(
    const SgKernelCfg& cfg, int32_t cid, int32_t numCores)
{
    DekkerVecLayout lay{};
    lay.m = cfg.m;
    lay.n = cfg.n;
    lay.k = cfg.k;
    lay.nSub = cfg.k >> 6;
    lay.gShift = (lay.nSub >= 16) ? 2 : 1;
    lay.gMask = (1 << lay.gShift) - 1;
    const int32_t nNPan = cfg.n >> 7;
    const int32_t aAivs = numCores - nNPan;
    const bool isA = cid < aAivs;
    const int32_t m16 = cfg.m >> 4;
    const int32_t q16 = (aAivs > 0) ? SafeDiv32(m16, aAivs) : 0;
    const int32_t r16 = m16 - q16 * aAivs;
    lay.myRows = isA ? ((q16 + ((cid < r16) ? 1 : 0)) << 4) : 0;
    lay.rBeg = isA ? ((cid * q16 + ((cid < r16) ? cid : r16)) << 4) : 0;
    lay.activeA = isA && (lay.myRows > 0);
    lay.panIdx = cid - aAivs;
    lay.activeB = (!isA) && (lay.panIdx >= 0) && (lay.panIdx < nNPan);
    lay.aGap = static_cast<uint16_t>((cfg.k - 64) >> 3);
    lay.bGap = static_cast<uint16_t>((cfg.n - 128) >> 3);
    lay.aSliceEl = static_cast<int64_t>(cfg.m) * 64;
    lay.bPanEl = 64LL * 128LL;
    lay.perSliceEl = 2LL * lay.aSliceEl + static_cast<int64_t>(nNPan) * (2LL * lay.bPanEl);
    return lay;
}

__aicore__ static inline void RunDekkerVecLoop(
    __gm__ float* gmA, __gm__ float* gmB, __gm__ half* wBase,
    const DekkerVecLayout& lay, const DekkerScaleState& st)
{
    __ubuf__ float* uSrc[2] = {
        reinterpret_cast<__ubuf__ float*>(0ULL), reinterpret_cast<__ubuf__ float*>(32768ULL)
    };
    __ubuf__ float* uWork = reinterpret_cast<__ubuf__ float*>(65536ULL);
    __ubuf__ half* uHi[2] = {
        reinterpret_cast<__ubuf__ half*>(98304ULL), reinterpret_cast<__ubuf__ half*>(114688ULL)
    };
    __ubuf__ half* uLo[2] = {
        reinterpret_cast<__ubuf__ half*>(131072ULL), reinterpret_cast<__ubuf__ half*>(147456ULL)
    };
    for (int32_t sl = 0; sl < lay.nSub; ++sl) {
        const int32_t cur = sl & 1;
        const int32_t nxt = cur ^ 1;
        if (sl + 1 < lay.nSub) {
            PrefetchDekkerSliceVec(uSrc[nxt], gmA, gmB, lay, sl + 1, nxt);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(cur);
        __gm__ half* wSl = wBase + static_cast<int64_t>(sl) * lay.perSliceEl;
        if (lay.activeA) {
            const int64_t offA = static_cast<int64_t>(lay.rBeg) * 64;
            QuantizeSplitF32ToFp16Pair(uSrc[cur], uWork, uHi[cur], uLo[cur],
                wSl + offA, wSl + lay.aSliceEl + offA, lay.myRows * 64, st.doA, st.gainA, cur);
        } else if (lay.activeB) {
            __gm__ half* wBP = wSl + 2LL * lay.aSliceEl + static_cast<int64_t>(lay.panIdx) * (2LL * lay.bPanEl);
            QuantizeSplitF32ToFp16Pair(uSrc[cur], uWork, uHi[cur], uLo[cur],
                wBP, wBP + lay.bPanEl, static_cast<int32_t>(lay.bPanEl), st.doB, st.gainB, cur);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(cur);
        SyncDekkerVecGroup(sl, lay.gShift, lay.gMask);
    }
}

__aicore__ static inline void InitDekkerVecPipe(
    __gm__ float* gmA, __gm__ float* gmB, __ubuf__ float* uProbe, bool hasScale)
{
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if (hasScale) {
        copy_gm_to_ubuf(uProbe, gmA, 0, 1, 8, 0, 0);
        copy_gm_to_ubuf(uProbe + 64, gmB, 0, 1, 8, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
}

__aicore__ static inline void RunDekkerVec(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t numCores = static_cast<int32_t>(get_block_num());
    const int32_t sA = UnpackExpHi(cfg.splitPacked);
    const int32_t sB = UnpackExpLo(cfg.splitPacked);
    const bool hasScale = (sA != 0) || (sB != 0);
    const DekkerVecLayout lay = BuildDekkerVecLayout(cfg, cid, numCores);
    if (get_subblockid() != 0) {
        RunDekkerVecIdleLane(lay.nSub, lay.gShift, lay.gMask, hasScale);
        return;
    }
    __gm__ float* gmA = reinterpret_cast<__gm__ float*>(rawA);
    __gm__ float* gmB = reinterpret_cast<__gm__ float*>(rawB);
    __gm__ float* gmC = reinterpret_cast<__gm__ float*>(rawC);
    __ubuf__ float* uSrc0 = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* uProbe = reinterpret_cast<__ubuf__ float*>(163840ULL);

    InitDekkerVecPipe(gmA, gmB, uProbe, hasScale);
    PrefetchDekkerSliceVec(uSrc0, gmA, gmB, lay, 0, 0);
    DekkerScaleState st{false, false, 1.0f, 1.0f, 1.0f};
    if (hasScale) {
        ProbeDekkerScales(uProbe, sA, sB, st);
    }
    RunDekkerVecLoop(gmA, gmB, reinterpret_cast<__gm__ half*>(rawWs), lay, st);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    if (hasScale) {
        AscendC::CrossCoreWaitFlag(3);
        if (st.doA || st.doB) {
            RescaleDekkerOutput(gmC, uSrc0, cfg.m, cfg.n, cid, numCores, st.invScale);
        }
    }
}
#endif

}

#endif
