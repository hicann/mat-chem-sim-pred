/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_VEC_HELPERS_H
#define PEO_VEC_HELPERS_H

#ifndef PEO_OPP_BUILD

#include "peo_common.h"
#include "peo_fallback.h"

namespace NsPeo {

__aicore__ inline void HalfOvlp1RowStoreMask(
    __gm__ int8_t* gmMask, uint32_t blkIdx, uint32_t maskStart, uint32_t sliceB, uint32_t totalMask)
{
    if (blkIdx < maskStart) {
        return;
    }
    const uint32_t mOff = (blkIdx - maskStart) * sliceB;
    if (mOff >= totalMask) {
        return;
    }
    const uint32_t cur = ((totalMask - mOff) < sliceB) ? (totalMask - mOff) : sliceB;
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(0U), static_cast<uint16_t>(0x0101U),
               static_cast<uint8_t>((cur + 255U) >> 8U), 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(gmMask + mOff),
                             reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, cur, 0U, 0U, 0U, 0U);
}

__aicore__ inline void HalfOvlp1RowLoop(
    __gm__ uint32_t* curGmX, __gm__ uint32_t* curGmZ, uint32_t curIn, uint32_t curOut,
    uint32_t inStride, uint32_t outStride, uint32_t coreM, uint32_t L, uint32_t P, uint32_t PD, uint8_t sBlk)
{
    const uint16_t lBlk = static_cast<uint16_t>(L >> 3U);
    const uint16_t pdBlk = static_cast<uint16_t>(PD >> 3U);
    const uint8_t rep8 = static_cast<uint8_t>((P + 7U) >> 3U);
    #pragma unroll 1
    for (uint32_t r = 0U; r < coreM; ++r) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (r + 1U < coreM) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(curIn + inStride)),
                            curGmX + L, 0, 1U, lBlk, 0U, 0U);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        ExpandHalfOvlp1RowPipeV(reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(curOut)),
                                reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(curIn)), rep8, sBlk);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(curGmZ, reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(curOut)),
                        0, 1U, pdBlk, 0U, 0U);
        curIn += inStride;
        curOut += outStride;
        curGmX += L;
        curGmZ += PD;
    }
}

__aicore__ inline void RunHalfOvlp1Row(HalfOvlp1RowPacket3 pkt)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t q3 = (blkIdx * 43U) >> 7U;
    const uint32_t g3 = blkIdx - q3 * 3U;
    const HalfOvlp1RowParams& prm = (g3 == 0U) ? pkt.s0.p : ((g3 == 1U) ? pkt.s1.p : pkt.s2);
    const uint32_t L = static_cast<uint32_t>(prm.pack0 & 0xFFFFULL);
    const uint32_t P = static_cast<uint32_t>((prm.pack0 >> 16U) & 0xFFFFULL);
    const uint32_t baseM = static_cast<uint32_t>((prm.pack0 >> 32U) & 0xFFULL);
    const uint32_t remM = static_cast<uint32_t>((prm.pack0 >> 40U) & 0xFFULL);
    const uint32_t maskStart = static_cast<uint32_t>((prm.pack0 >> 48U) & 0xFFULL);
    const uint8_t sBlk = static_cast<uint8_t>((prm.pack0 >> 56U) & 0xFFULL);
    const uint32_t totalMask = static_cast<uint32_t>(prm.pack1 & 0xFFFFULL);
    const uint32_t sliceB = static_cast<uint32_t>((prm.pack1 >> 16U) & 0xFFFFULL);
    const uint32_t inStride = static_cast<uint32_t>((prm.pack1 >> 32U) & 0xFFFFULL);
    const uint32_t outStride = static_cast<uint32_t>((prm.pack1 >> 48U) & 0xFFFFULL);
    const uint32_t mStart = blkIdx * baseM + ((blkIdx < remM) ? blkIdx : remM);
    const uint32_t coreM = baseM + ((blkIdx < remM) ? 1U : 0U);
    const uint32_t PD = P * (static_cast<uint32_t>(sBlk) << 4U);
    const uint32_t curIn = 8192U;
    const uint32_t curOut = 8192U + 4U * inStride + 256U;
    __gm__ uint32_t* curGmX = reinterpret_cast<__gm__ uint32_t*>(prm.x) + static_cast<uint64_t>(mStart) * L;
    __gm__ uint32_t* curGmZ = reinterpret_cast<__gm__ uint32_t*>(prm.z) + static_cast<uint64_t>(mStart) * PD;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(curIn), curGmX, 0, 1U, static_cast<uint16_t>(L >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    HalfOvlp1RowStoreMask(reinterpret_cast<__gm__ int8_t*>(prm.pad_mask), blkIdx, maskStart, sliceB, totalMask);
    HalfOvlp1RowLoop(curGmX, curGmZ, curIn, curOut, inStride, outStride, coreM, L, P, PD, sBlk);
}

struct HalfOvlpBatchCfg {
    uint32_t M;
    uint32_t L;
    uint32_t P;
    uint32_t PD;
    uint32_t sBlk;
    uint32_t mStart;
    uint32_t coreM;
    uint32_t firstR;
    uint32_t batchR;
    uint32_t out0Off;
    uint32_t in1Off;
    uint32_t out1Off;
    uint32_t maskStartCore;
    uint32_t maskBaseB;
    uint32_t maskRemB;
};

__aicore__ inline HalfOvlpBatchCfg DecodeHalfOvlpBatch(
    uint32_t blkIdx, uint64_t pack0, uint64_t pack1, uint64_t pack2, uint64_t pack3)
{
    HalfOvlpBatchCfg c{};
    c.M = static_cast<uint32_t>(pack0 & 0xFFFFFFFFULL);
    c.L = static_cast<uint32_t>((pack0 >> 32U) & 0xFFFFULL);
    c.P = static_cast<uint32_t>((pack0 >> 48U) & 0xFFFFULL);
    const uint32_t baseB = static_cast<uint32_t>(pack1 & 0xFFFFULL);
    const uint32_t remB = static_cast<uint32_t>((pack1 >> 16U) & 0xFFFFULL);
    c.firstR = static_cast<uint32_t>((pack1 >> 32U) & 0xFFULL);
    c.batchR = static_cast<uint32_t>((pack1 >> 40U) & 0xFFULL);
    const uint32_t stepM = static_cast<uint32_t>((pack1 >> 48U) & 0xFFULL);
    c.maskStartCore = static_cast<uint32_t>((pack1 >> 56U) & 0xFFULL);
    c.out0Off = static_cast<uint32_t>(pack2 & 0xFFFFFULL);
    c.in1Off = static_cast<uint32_t>((pack2 >> 20U) & 0xFFFFFULL);
    c.out1Off = static_cast<uint32_t>((pack2 >> 40U) & 0xFFFFFULL);
    c.maskBaseB = static_cast<uint32_t>(pack3 & 0xFFFFFFFFULL);
    c.maskRemB = static_cast<uint32_t>((pack3 >> 32U) & 0xFFULL);
    const uint32_t halfBlk = static_cast<uint32_t>((pack3 >> 40U) & 0xFFULL);
    c.sBlk = static_cast<uint32_t>((pack3 >> 48U) & 0xFFULL);
    const uint32_t logIdx = (halfBlk == 0U)
                                ? blkIdx
                                : (((blkIdx & 1U) == 0U) ? (blkIdx >> 1U) : (halfBlk + (blkIdx >> 1U)));
    const uint32_t bStart = logIdx * baseB + ((logIdx < remB) ? logIdx : remB);
    const uint32_t bCnt = baseB + ((logIdx < remB) ? 1U : 0U);
    c.mStart = bStart * stepM;
    c.coreM = bCnt * stepM;
    c.PD = c.P * (c.sBlk << 4U);
    return c;
}

__aicore__ inline void RunHalfOvlpBatchStep(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ, const HalfOvlpBatchCfg& cfg,
    AscendC::LocalTensor<uint32_t>& ubOut, AscendC::LocalTensor<uint32_t>& ubIn,
    uint32_t mCur, uint32_t curR, uint32_t mNxt, uint32_t nxtR, uint32_t mEnd, uint32_t step)
{
    const uint32_t slot = step & 1U;
    const uint32_t next = slot ^ 1U;
    const event_t evCur = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t evNxt = (next == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t evOut = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
    if (mNxt < mEnd) {
        if (step >= 1U) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evNxt);
        }
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>((next == 0U) ? 0U : cfg.in1Off)),
                        gmX + static_cast<uint64_t>(mNxt) * cfg.L,
                        0, 1U, static_cast<uint16_t>((nxtR * cfg.L) >> 3U), 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evNxt);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evCur);
    if (step >= 2U) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOut);
    }
    ExpandHalfOvlpBatchedPipeV(ubOut, ubIn, static_cast<uint8_t>(curR), cfg.P >> 3U, cfg.P & 7U,
                               static_cast<uint16_t>(cfg.PD >> 3U), static_cast<uint16_t>(cfg.L >> 3U), cfg.sBlk);
    const bool hasAfterNxt = (mNxt + nxtR) < mEnd;
    if (hasAfterNxt) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evCur);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evCur);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evCur);
    copy_ubuf_to_gm(gmZ + static_cast<uint64_t>(mCur) * cfg.PD,
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>((slot == 0U) ? cfg.out0Off : cfg.out1Off)),
                    0, 1U, static_cast<uint16_t>((curR * cfg.PD) >> 3U), 0U, 0U);
    if (hasAfterNxt) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOut);
    }
}

__aicore__ inline void RunHalfOvlpBatchLoop(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ, const HalfOvlpBatchCfg& cfg, uint32_t r0)
{
    AscendC::LocalTensor<uint32_t> ubIn0(AscendC::TPosition::VECCALC, 0U, cfg.batchR * cfg.L);
    AscendC::LocalTensor<uint32_t> ubOut0(AscendC::TPosition::VECCALC, cfg.out0Off, cfg.batchR * cfg.PD);
    AscendC::LocalTensor<uint32_t> ubIn1(AscendC::TPosition::VECCALC, cfg.in1Off, cfg.batchR * cfg.L);
    AscendC::LocalTensor<uint32_t> ubOut1(AscendC::TPosition::VECCALC, cfg.out1Off, cfg.batchR * cfg.PD);
    const uint32_t mEnd = cfg.mStart + cfg.coreM;
    uint32_t mCur = cfg.mStart;
    uint32_t curR = r0;
    uint32_t step = 0U;
    #pragma clang loop unroll(disable)
    while (mCur < mEnd) {
        const uint32_t mNxt = mCur + curR;
        const uint32_t nxtR = ((mEnd - mNxt) > cfg.batchR) ? cfg.batchR : (mEnd - mNxt);
        const bool s0 = ((step & 1U) == 0U);
        RunHalfOvlpBatchStep(gmX, gmZ, cfg, s0 ? ubOut0 : ubOut1, s0 ? ubIn0 : ubIn1,
                             mCur, curR, mNxt, nxtR, mEnd, step);
        mCur = mNxt;
        curR = nxtR;
        ++step;
    }
}

__aicore__ inline void Vnchw16StoreMask(
    __gm__ int8_t* gmMask, uint32_t blkIdx, uint32_t maskStart,
    uint32_t maskBaseB, uint32_t maskRemB, uint32_t totalMask, uint32_t padMaskOff)
{
    if (blkIdx < maskStart) {
        return;
    }
    uint64_t byteStart = 0ULL;
    uint64_t byteEnd = 0ULL;
    if (!ComputeMaskByteRange(totalMask, blkIdx - maskStart, maskBaseB, maskRemB, byteStart, byteEnd)) {
        return;
    }
    const uint32_t cur = static_cast<uint32_t>(byteEnd - byteStart);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(padMaskOff)),
               static_cast<uint16_t>(0x0101U), static_cast<uint8_t>((cur + 255U) >> 8U), 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
    RawStoreI8(gmMask + byteStart, padMaskOff, cur);
}

__aicore__ inline void Vnchw16ClearLargeDrop(__ubuf__ uint64_t* ubVM, uint32_t coreM,
                                             uint32_t L, uint32_t lAln, uint32_t drop)
{
    uint32_t pos = lAln;
    #pragma unroll 1
    for (uint32_t r = 0U; r < coreM; ++r) {
        const uint32_t end = pos + drop - 1U;
        const uint32_t w0 = pos >> 6U;
        const uint32_t w1 = end >> 6U;
        const uint32_t b0 = pos & 63U;
        const uint32_t b1 = end & 63U;
        ubVM[w0] = (b0 == 0U) ? 0ULL : ((1ULL << b0) - 1ULL);
        for (uint32_t w = w0 + 1U; w < w1; ++w) {
            ubVM[w] = 0ULL;
        }
        ubVM[w1] = (b1 >= 63U) ? 0ULL : (~0ULL << (b1 + 1U));
        pos += L;
    }
}

__aicore__ inline void Vnchw16FillDropMask(__ubuf__ uint64_t* ubVM, uint32_t coreM, uint32_t L,
                                           uint32_t lAln, uint32_t drop, uint32_t inElems)
{
    const uint32_t vmQ = (inElems + 63U) >> 6U;
    if (drop == 1U) {
        uint32_t nextPos = lAln;
        #pragma unroll 1
        for (uint32_t w = 0U; w < vmQ; ++w) {
            uint64_t word = ~0ULL;
            if ((nextPos >> 6U) == w) {
                word = ~(1ULL << (nextPos & 63U));
                nextPos += L;
            }
            ubVM[w] = word;
        }
        return;
    }
    #pragma unroll 4
    for (uint32_t i = 0U; i < vmQ; ++i) {
        ubVM[i] = ~0ULL;
    }
    if (drop > 64U) {
        Vnchw16ClearLargeDrop(ubVM, coreM, L, lAln, drop);
        return;
    }
    uint32_t pos = lAln;
    const uint64_t dropMask = (drop == 64U) ? ~0ULL : ((1ULL << drop) - 1ULL);
    #pragma unroll 1
    for (uint32_t r = 0U; r < coreM; ++r) {
        const uint32_t w0 = pos >> 6U;
        const uint32_t b0 = pos & 63U;
        ubVM[w0] = ~(dropMask << b0);
        if (b0 + drop > 64U) {
            ubVM[w0 + 1U] = ~(dropMask >> (64U - b0));
        }
        pos += L;
    }
}

__aicore__ inline void Vnchw16LoadVaLo(uint32_t srcBlk, uint32_t lAlnBlk, uint32_t tBlk)
{
    __ubuf__ uint64_t* vaU64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    constexpr uint64_t kRep4 = 0x0001000100010001ULL;
    constexpr uint64_t kS4 = 0x0004000400040004ULL;
    const uint64_t lStep4 = static_cast<uint64_t>(lAlnBlk << 2U) * kRep4;
    uint64_t a0 = static_cast<uint64_t>(srcBlk) |
                  (static_cast<uint64_t>(srcBlk + lAlnBlk) << 16U) |
                  (static_cast<uint64_t>(srcBlk + (lAlnBlk << 1U)) << 32U) |
                  (static_cast<uint64_t>(srcBlk + lAlnBlk * 3U) << 48U);
    vaU64[0] = (a0 & ~0xFFFFULL) | 16ULL;
    vaU64[1] = a0 + lStep4;
    vaU64[2] = a0 + lStep4 * 2ULL;
    vaU64[3] = a0 + lStep4 * 3ULL;
    uint64_t tB4 = static_cast<uint64_t>(tBlk) * kRep4 + 0x0003000200010000ULL;
    vaU64[4] = tB4;
    vaU64[5] = tB4 + kS4;
    vaU64[6] = tB4 + kS4 * 2ULL;
    vaU64[7] = tB4 + kS4 * 3ULL;
}

__aicore__ inline void Vnchw16LoadVaHi(uint32_t toutBlk, uint32_t outBlk, uint32_t pdBlk)
{
    constexpr uint64_t kRep4 = 0x0001000100010001ULL;
    __ubuf__ uint64_t* vaHi = reinterpret_cast<__ubuf__ uint64_t*>(448U);
    const uint64_t iB4 = static_cast<uint64_t>(toutBlk) * kRep4 + 0x0006000400020000ULL;
    vaHi[0] = iB4;
    vaHi[1] = iB4 + 0x0008000800080008ULL;
    vaHi[2] = iB4 + kRep4;
    vaHi[3] = iB4 + 0x0009000900090009ULL;
    const uint64_t pStep2 = static_cast<uint64_t>(pdBlk << 1U) * kRep4;
    uint64_t d0 = static_cast<uint64_t>(outBlk) |
                  (static_cast<uint64_t>(outBlk + (pdBlk << 3U)) << 16U) |
                  (static_cast<uint64_t>(outBlk + pdBlk) << 32U) |
                  (static_cast<uint64_t>(outBlk + pdBlk * 9U) << 48U);
    vaHi[4] = d0;
    vaHi[5] = d0 + pStep2;
    vaHi[6] = d0 + pStep2 * 2ULL;
    vaHi[7] = d0 + pStep2 * 3ULL;
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    vld_va_reg(VA4, vaHi,      L128);
    vld_va_reg(VA5, vaHi,      H128);
    vld_va_reg(VA6, vaHi + 4U, L128);
    vld_va_reg(VA7, vaHi + 4U, H128);
}

__aicore__ inline void Vnchw16ExpandAndStore(
    uint32_t tBlk, uint32_t toutBlk, uint32_t outBlk, uint32_t P, uint32_t D, uint32_t S,
    uint32_t coreM, uint32_t pdBlk, __gm__ uint32_t* gmZ)
{
    __ubuf__ int32_t* pT = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(tBlk << 5U));
    __ubuf__ int32_t* pTout = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(toutBlk << 5U));
    vadds(pTout, pT, 0, static_cast<uint8_t>(P), 1U, 1U, static_cast<uint8_t>(D << 1U), static_cast<uint8_t>(S << 1U));
    if (D > 4U) {
        if (D < 8U) {
            set_vector_mask(0ULL, (1ULL << ((D - 4U) << 4U)) - 1ULL);
        }
        vadds(pTout + 64U, pT + 64U, 0, static_cast<uint8_t>(P), 1U, 1U,
              static_cast<uint8_t>(D << 1U), static_cast<uint8_t>(S << 1U));
        if (D < 8U) {
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
    Vnchw16LoadVaHi(toutBlk, outBlk, pdBlk);
    AscendC::PipeBarrier<PIPE_V>();
    scatter_vnchwconv_b32(VA6, VA4, static_cast<uint8_t>(pdBlk), 1U, 16U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(gmZ, reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(outBlk << 5U)),
                    0, 1U, static_cast<uint16_t>(coreM * pdBlk), 0U, 0U);
}

__aicore__ inline void RunVnchw16Compute(
    uint64_t pack0, uint64_t pack2, uint32_t coreM, uint32_t inElems, __gm__ uint32_t* gmZ)
{
    const uint32_t L = static_cast<uint32_t>(pack0 & 0xFFFULL);
    const uint32_t P = static_cast<uint32_t>((pack0 >> 12U) & 0xFFULL);
    const uint32_t D = static_cast<uint32_t>((pack0 >> 20U) & 0xFFULL);
    const uint32_t S = static_cast<uint32_t>((pack0 >> 28U) & 0xFFULL);
    const uint32_t lUse = static_cast<uint32_t>((pack0 >> 36U) & 0xFFULL);
    const uint32_t lAlnBlk = static_cast<uint32_t>((pack0 >> 44U) & 0x3FULL);
    const uint32_t alnBlk = static_cast<uint32_t>(pack2 & 0x1FFFULL);
    const uint32_t tBlk = static_cast<uint32_t>((pack2 >> 13U) & 0x1FFFULL);
    const uint32_t toutBlk = static_cast<uint32_t>((pack2 >> 26U) & 0x1FFFULL);
    const uint32_t outBlk = static_cast<uint32_t>((pack2 >> 39U) & 0x1FFFULL);
    const uint32_t drop = L - (lAlnBlk << 3U);
    Vnchw16LoadVaLo((drop == 0U) ? 16U : alnBlk, lAlnBlk, tBlk);
    if (drop > 0U) {
        Vnchw16FillDropMask(reinterpret_cast<__ubuf__ uint64_t*>(128U), coreM, L, lAlnBlk << 3U, drop, inElems);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    __ubuf__ uint64_t* vaU64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    vld_va_reg(VA0, vaU64, L128);
    vld_va_reg(VA1, vaU64, H128);
    vld_va_reg(VA2, vaU64 + 4U, L128);
    vld_va_reg(VA3, vaU64 + 4U, H128);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (drop > 0U) {
        set_mask_count();
        set_vector_mask(0ULL, inElems);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(alnBlk << 5U)),
                  reinterpret_cast<__ubuf__ uint32_t*>(512U),
                  reinterpret_cast<__ubuf__ uint32_t*>(128U), 1U, 1U, 0U, 8U, 0U);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
    }
    scatter_vnchwconv_b32(VA2, VA0, static_cast<uint8_t>((lUse + 7U) >> 3U), 16U, 1U);
    AscendC::PipeBarrier<PIPE_V>();
    Vnchw16ExpandAndStore(tBlk, toutBlk, outBlk, P, D, S, coreM, (P * D) >> 3U, gmZ);
}

__aicore__ inline void RunBulkCopyLoop(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ, uint64_t eStart, uint64_t eEnd, uint32_t chunkElems)
{
    constexpr uint32_t kSlot1Off = 57344U;
    const uint64_t coreElems = eEnd - eStart;
    const uint32_t numChunks = static_cast<uint32_t>((coreElems + chunkElems - 1ULL) / chunkElems);
    for (uint32_t c = 0U; c < numChunks; ++c) {
        const uint32_t slot = c & 1U;
        const uint32_t next = slot ^ 1U;
        const event_t evCur = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        const event_t evNxt = (next == 0U) ? EVENT_ID0 : EVENT_ID1;
        const event_t evOut = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
        const uint64_t curOff = eStart + static_cast<uint64_t>(c) * chunkElems;
        const uint32_t curElems = ((eEnd - curOff) > chunkElems) ? chunkElems : static_cast<uint32_t>(eEnd - curOff);
        if (c + 1U < numChunks) {
            if (c >= 1U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>((next == 0U) ? EVENT_ID2 : EVENT_ID3);
            }
            const uint64_t nxtOff = eStart + static_cast<uint64_t>(c + 1U) * chunkElems;
            const uint32_t nxtElems = ((eEnd - nxtOff) > chunkElems) ? chunkElems : static_cast<uint32_t>(eEnd - nxtOff);
            RawLoadU32((next == 0U) ? 0U : kSlot1Off, gmX + nxtOff, nxtElems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(evNxt);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evCur);
        RawStoreU32(gmZ + curOff, (slot == 0U) ? 0U : kSlot1Off, curElems);
        if (c + 2U < numChunks) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evOut);
        }
    }
}

__aicore__ inline void RunGeneralBatchDevice(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint32_t M, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t stepM, uint32_t baseB, uint32_t remB, uint32_t maskBaseB, uint32_t maskRemB)
{
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z);
    __gm__ int8_t* gmMask = reinterpret_cast<__gm__ int8_t*>(pad_mask);
    const uint64_t totalMaskBytes = static_cast<uint64_t>(M) * P;
    uint32_t mStart = 0U;
    uint32_t mEnd = 0U;
    if (!ComputeRowRange(blkIdx, baseB, remB, stepM, M, mStart, mEnd)) {
        StoreGmMaskSliceRaw(gmMask, totalMaskBytes, blkIdx, maskBaseB, maskRemB, 1U, kFbMaskOff, true);
        return;
    }
    const uint32_t PD = P * D;
    const uint32_t coreM = mEnd - mStart;
    const uint32_t safePD = (PD > 0U) ? PD : 1U;
    const uint32_t safeL = (L > 0U) ? L : 1U;
    uint32_t maxBatchM = ((kGatherMaxElems / safePD) < (kGatherMaxElems / safeL))
                             ? (kGatherMaxElems / safePD)
                             : (kGatherMaxElems / safeL);
    if (maxBatchM > coreM) {
        maxBatchM = coreM;
    }
    if (coreM >= 12U && (coreM * PD) >= 2048U && maxBatchM >= coreM) {
        maxBatchM = (coreM + 1U) >> 1U;
    }
    if (maxBatchM < 1U) {
        maxBatchM = 1U;
    }
    const uint32_t numChunks = (coreM + maxBatchM - 1U) / maxBatchM;
    const uint32_t safeChunks = (numChunks > 0U) ? numChunks : 1U;
    const uint32_t batchM = (coreM + safeChunks - 1U) / safeChunks;
    const uint32_t r0 = (coreM < batchM) ? coreM : batchM;
    RawLoadU32(kFbIn0Off, gmX + static_cast<uint64_t>(mStart) * L, r0 * L);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    StoreGmMaskSliceRaw(gmMask, totalMaskBytes, blkIdx, maskBaseB, maskRemB, 1U, kFbMaskOff, true);
    BuildBatchIdxCompact(kFbIdxOff, batchM, L, P, D, S);
    RunDbGatherRowsLoop(gmX, gmZ, mStart, mEnd, batchM, 0U, L, PD);
}

}  // namespace NsPeo

#endif  // PEO_OPP_BUILD

#endif  // PEO_VEC_HELPERS_H
