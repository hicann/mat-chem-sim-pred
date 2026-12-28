/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SWG_D1_HELPERS_H
#define SWG_D1_HELPERS_H

#include "swg_fallback.h"

namespace NsSlidingWindowGather {

__aicore__ inline void EmitDirectSlabIdxChunk(
    __gm__ int32_t* gmIdxPtr, __ubuf__ int32_t* basePtr, const uint32_t* idxOff,
    uint32_t win, uint32_t stride, uint32_t pStart, uint32_t myP, uint32_t idxCapW,
    uint32_t& idxDoneW, uint32_t& idxSlot, bool* idxBusy)
{
    if (idxDoneW >= myP) {
        return;
    }
    const uint32_t remI = myP - idxDoneW;
    const uint32_t cntI = (remI < idxCapW) ? remI : idxCapW;
    const uint32_t pCur = pStart + idxDoneW;
    const int32_t ev = (idxSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
    if (idxBusy[idxSlot]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        idxBusy[idxSlot] = false;
    }
    __ubuf__ int32_t* dst = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(idxOff[idxSlot]));
    #pragma unroll 1
    for (uint32_t k = 0U; k < cntI; ++k) {
        RawVaddsNorm64(dst + k * win, basePtr, static_cast<int32_t>((pCur + k) * stride), win);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmIdxPtr + static_cast<uint64_t>(pCur) * win),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(idxOff[idxSlot])),
                    0, 1U, static_cast<uint16_t>((cntI * win) >> 3U), 0U, 0U);
    idxDoneW += cntI;
    if (idxDoneW + idxCapW < myP) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
        idxBusy[idxSlot] = true;
    }
    idxSlot ^= 1U;
}

__aicore__ inline void EmitSlabIdxDbuf(
    __gm__ int32_t* gmIdxPtr, AscendC::LocalTensor<int32_t>& ubBaseWin,
    AscendC::LocalTensor<int32_t>& ubIdx0, AscendC::LocalTensor<int32_t>& ubIdx1,
    const uint32_t* idxOff, uint32_t win, uint32_t stride, uint32_t pStart, uint32_t myP,
    uint32_t maxIdxW, uint32_t totalIdxChunks, uint32_t& idxChunkId, uint32_t& idxDoneW, bool* idxBusy)
{
    const uint32_t remIdx = myP - idxDoneW;
    const uint32_t cntW = (remIdx < maxIdxW) ? remIdx : maxIdxW;
    const uint32_t pCur = pStart + idxDoneW;
    const uint32_t s = idxChunkId & 1U;
    const int32_t ev = static_cast<int32_t>(2U + s);
    if (idxBusy[s]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        idxBusy[s] = false;
    }
    AscendC::LocalTensor<int32_t>& ubIdx = (s == 0U) ? ubIdx0 : ubIdx1;
    for (uint32_t k = 0U; k < cntW; ++k) {
        AscendC::Adds<int32_t>(ubIdx[k * win], ubBaseWin, static_cast<int32_t>((pCur + k) * stride), win);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmIdxPtr + static_cast<uint64_t>(pCur) * win),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(idxOff[s])),
                    0, 1U, static_cast<uint16_t>((cntW * win) >> 3U), 0U, 0U);
    if (idxChunkId + 2U < totalIdxChunks) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
        idxBusy[s] = true;
    }
    ++idxChunkId;
    idxDoneW += cntW;
}

__aicore__ inline void EmitRb2IdxChunk(
    __gm__ int32_t* gmIdxPtr, __ubuf__ int32_t* basePtr, __ubuf__ int32_t* idxPtr, uint32_t kIdxOff,
    uint32_t win, uint32_t stride, uint32_t wIdxStart, uint32_t myIdxW, uint32_t maxIdxW,
    uint32_t& idxDoneW, bool& idxBusy)
{
    if (idxBusy) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();
        idxBusy = false;
    }
    const uint32_t rem = myIdxW - idxDoneW;
    const uint32_t cnt = (rem < maxIdxW) ? rem : maxIdxW;
    const uint32_t pCur = wIdxStart + idxDoneW;
    #pragma unroll 1
    for (uint32_t k = 0U; k < cnt; ++k) {
        RawVaddsNorm64(idxPtr + k * win, basePtr, static_cast<int32_t>((pCur + k) * stride), win);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmIdxPtr + static_cast<uint64_t>(pCur) * win),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)),
                    0, 1U, static_cast<uint16_t>((cnt * win) >> 3U), 0U, 0U);
    idxDoneW += cnt;
    if (idxDoneW < myIdxW) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        idxBusy = true;
    }
}

__aicore__ inline void Rb2Prologue(
    __gm__ uint32_t* gmOutPtr, uint32_t strideElems, uint32_t strideBytes, uint16_t strideBlk,
    uint32_t totalChunks, uint32_t hEnd, uint32_t& h, uint32_t& readyUpTo, uint32_t& readySlot,
    uint32_t& s0, bool* slotBusy)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    readyUpTo = 1U;
    readySlot = 1U;
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmOutPtr + static_cast<uint64_t>(h) * strideElems),
                    reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, strideBlk, 0U, 0U);
    if ((h & 1U) != 0U || h + 1U >= hEnd) {
        ++h;
        return;
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
    readyUpTo = 2U;
    readySlot = 2U;
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmOutPtr + static_cast<uint64_t>(h + 1U) * strideElems),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(strideBytes)),
                    0, 1U, strideBlk, 0U, 0U);
    if (4U < totalChunks) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        slotBusy[0] = true;
    }
    h += 2U;
    s0 = 1U;
}

__aicore__ inline void Rb2StepOut(
    __gm__ uint32_t* gmOutPtr, uint32_t strideElems, uint32_t strideBytes,
    uint16_t strideBlk, uint16_t winBlk, uint32_t cFirst, uint32_t totalChunks, uint32_t hEnd,
    uint32_t& h, uint32_t& s0, bool* slotBusy)
{
    if (h + 1U >= hEnd) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmOutPtr + static_cast<uint64_t>(h) * strideElems),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(s0 * strideBytes)),
                        0, 1U, strideBlk, 0U, 0U);
        ++h;
        return;
    }
    const uint32_t wAbs = h >> 1U;
    __gm__ uint32_t* outBase = gmOutPtr + static_cast<uint64_t>(wAbs) * (strideElems << 1U);
    if (s0 < 3U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outBase),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(s0 * strideBytes)),
                        0, 1U, winBlk, 0U, 0U);
    } else {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outBase),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(3U * strideBytes)),
                        0, 1U, strideBlk, 0U, 0U);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outBase + strideElems),
                        reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, strideBlk, 0U, 0U);
    }
    if ((wAbs - cFirst) + 4U < totalChunks) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(static_cast<int32_t>(s0));
        slotBusy[s0] = true;
    }
    s0 = (s0 + 1U) & 3U;
    h += 2U;
}

__aicore__ inline void RbGenStep(
    __gm__ uint32_t* gmXPtr, __gm__ uint32_t* gmOutPtr, uint32_t pStart, uint32_t w,
    uint32_t ratio, uint32_t numSlots, uint32_t totalChunks, uint32_t strideElems,
    uint32_t strideBytes, uint32_t winElems, uint16_t strideBlk, uint16_t winBlk, uint32_t& readyUpTo)
{
    while (readyUpTo < w + ratio) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(static_cast<int32_t>(readyUpTo % numSlots));
        ++readyUpTo;
    }
    const uint32_t s0 = w % numSlots;
    __gm__ uint32_t* outBase = gmOutPtr + static_cast<uint64_t>(pStart + w) * winElems;
    if (s0 + ratio <= numSlots) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outBase),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(s0 * strideBytes)),
                        0, 1U, winBlk, 0U, 0U);
    } else {
        const uint32_t len1 = (numSlots - s0) * strideElems;
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outBase),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(s0 * strideBytes)),
                        0, 1U, static_cast<uint16_t>(len1 >> 3U), 0U, 0U);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(outBase + len1), reinterpret_cast<__ubuf__ void*>(0U),
                        0, 1U, static_cast<uint16_t>((winElems - len1) >> 3U), 0U, 0U);
    }
    const uint32_t nextChunk = w + numSlots;
    if (nextChunk < totalChunks) {
        const int32_t ev = static_cast<int32_t>(s0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        AscendC::PipeBarrier<PIPE_MTE2>();
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(s0 * strideBytes)),
                        reinterpret_cast<__gm__ void*>(gmXPtr + static_cast<uint64_t>(pStart + nextChunk) * strideElems),
                        0, 1U, strideBlk, 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
    }
}

__aicore__ inline void RbGenDrainIdx(
    __gm__ int32_t* gmIdxPtr, AscendC::LocalTensor<int32_t>& ubBaseWin, AscendC::LocalTensor<int32_t>& ubIdx,
    uint32_t kIdxOff, uint32_t win, uint32_t stride, uint32_t pStart, uint32_t myP, uint32_t maxIdxW)
{
    uint32_t idxDoneW = 0U;
    bool idxBusy = false;
    while (idxDoneW < myP) {
        if (idxBusy) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            idxBusy = false;
        }
        const uint32_t rem = myP - idxDoneW;
        const uint32_t cnt = (rem < maxIdxW) ? rem : maxIdxW;
        const uint32_t pCur = pStart + idxDoneW;
        for (uint32_t k = 0U; k < cnt; ++k) {
            AscendC::Adds<int32_t>(ubIdx[k * win], ubBaseWin, static_cast<int32_t>((pCur + k) * stride), win);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmIdxPtr + static_cast<uint64_t>(pCur) * win),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)),
                        0, 1U, static_cast<uint16_t>((cnt * win) >> 3U), 0U, 0U);
        idxDoneW += cnt;
        if (idxDoneW < myP) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            idxBusy = true;
        }
    }
}

__aicore__ inline void FillTinyW3Idx(
    uint32_t kIdxOff, uint32_t kOffOff, uint32_t P, uint32_t stride, uint32_t dilation, bool writeOff)
{
    __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kIdxOff));
    __ubuf__ uint64_t* off64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kOffOff));
    const uint32_t d2 = dilation << 1U;
    const uint32_t s2 = stride << 1U;
    const uint32_t n2 = (P + 1U) >> 1U;
    uint32_t r0 = 0U;
    #pragma unroll 1
    for (uint32_t p = 0U; p < n2; ++p) {
        const uint32_t r1 = r0 + stride;
        const uint64_t q0 = static_cast<uint64_t>(r0) | (static_cast<uint64_t>(r0 + dilation) << 32U);
        const uint64_t q1 = static_cast<uint64_t>(r0 + d2) | (static_cast<uint64_t>(r1) << 32U);
        const uint64_t q2 = static_cast<uint64_t>(r1 + dilation) | (static_cast<uint64_t>(r1 + d2) << 32U);
        idx64[0] = q0;
        idx64[1] = q1;
        idx64[2] = q2;
        if (writeOff) {
            off64[0] = q0 << 2U;
            off64[1] = q1 << 2U;
            off64[2] = q2 << 2U;
            off64 += 3;
        }
        idx64 += 3;
        r0 += s2;
    }
}

__aicore__ inline void TinyVgatherAndStore(
    GM_ADDR out, GM_ADDR index, uint32_t kIdxOff, uint32_t kOffOff, uint32_t kOutOff,
    uint32_t xOff, uint32_t totalPI)
{
    const uint32_t bytes = totalPI << 2U;
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(index),
                              reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)),
                              0, 1U, bytes, 0U, 0U, 0U, 0U);
    set_mask_norm();
    set_vector_mask(0ULL, (totalPI >= 64U) ? ~0ULL : ((~0ULL) >> (64U - totalPI)));
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kOutOff)),
            reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kOffOff)), xOff, 8U, 1U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(out),
                              reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kOutOff)),
                              0, 1U, bytes, 0U, 0U, 0U, 0U);
}

__aicore__ inline void EmitSmallSlabIdx(
    __gm__ int32_t* gmIdx, uint32_t kIdxOff, int32_t base0, uint32_t myP, int32_t strideStep)
{
    SeedSeq8U64(kIdxOff, base0, 1);
    set_mask_norm();
    ExpandArange64(kIdxOff, 64U, true);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kIdxOff));
    const uint32_t myIdxEnd = myP << 6U;
    int32_t ow = strideStep;
    #pragma unroll 1
    for (uint32_t k = 64U; k < myIdxEnd; k += 64U) {
        vadds(ip + k, ip, ow, 1U, 1U, 1U, 8U, 8U);
        ow += strideStep;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmIdx),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)),
                    0, 1U, static_cast<uint16_t>(myP << 3U), 0U, 0U);
}

__aicore__ inline void Contig1DStep(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t C, uint32_t chunkPI,
    const uint32_t* xOff, const uint32_t* idxOff, uint64_t pos, uint64_t piEnd,
    uint32_t slot, bool* busy, bool& baseBuilt)
{
    const uint32_t curPI = ((piEnd - pos) < chunkPI) ? static_cast<uint32_t>(piEnd - pos) : chunkPI;
    const uint32_t curAln = (curPI + 63U) & ~63U;
    if (busy[slot]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
        AscendC::PipeBarrier<PIPE_MTE2>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U + slot);
        busy[slot] = false;
    }
    RawLoadU32(xOff[slot], reinterpret_cast<__gm__ uint32_t*>(x) + pos * C, curPI * C);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(slot);
    const bool hasNext = (pos + curPI) < piEnd;
    if (!baseBuilt) {
        BuildArangeI32Fast64(idxOff[slot], static_cast<int32_t>(pos), curAln, hasNext);
        baseBuilt = true;
    } else {
        RawVaddsNorm64(reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(idxOff[slot])),
                       reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(idxOff[slot ^ 1U])),
                       static_cast<int32_t>(chunkPI), curAln);
        if (hasNext) {
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2U + slot);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(slot);
    RawStoreU32(reinterpret_cast<__gm__ uint32_t*>(out) + pos * C, xOff[slot], curPI * C);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2U + slot);
    RawStoreI32(reinterpret_cast<__gm__ int32_t*>(index) + pos, idxOff[slot], curPI);
    if (pos + curPI < piEnd && (piEnd - pos - curPI) > chunkPI) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U + slot);
        busy[slot] = true;
    }
}

__aicore__ inline void DirectSlabStoreLoop(
    __gm__ uint32_t* gmOut, __gm__ int32_t* gmIdx, __ubuf__ int32_t* basePtr, const uint32_t* idxOff,
    uint32_t win, uint32_t stride, uint32_t pStart, uint32_t myP, uint32_t kSplitW, uint32_t kIdxCapW,
    bool needWait1, uint32_t& idxDoneW, uint32_t& idxSlot, bool* idxBusy)
{
    uint32_t nextIdxTrigger = kIdxCapW;
    for (uint32_t w = 0U; w < myP; ++w) {
        if (needWait1 && w == kSplitW) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            needWait1 = false;
        }
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmOut + static_cast<uint64_t>(w) * win),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(w * (stride << 2U))),
                        0, 1U, static_cast<uint16_t>(win >> 3U), 0U, 0U);
        if (w + 1U == nextIdxTrigger || w + 1U == myP) {
            nextIdxTrigger += kIdxCapW;
            EmitDirectSlabIdxChunk(gmIdx, basePtr, idxOff, win, stride, pStart, myP, kIdxCapW,
                                   idxDoneW, idxSlot, idxBusy);
        }
    }
    while (idxDoneW < myP) {
        EmitDirectSlabIdxChunk(gmIdx, basePtr, idxOff, win, stride, pStart, myP, kIdxCapW,
                               idxDoneW, idxSlot, idxBusy);
    }
}

__aicore__ inline void Rb2PrefetchAndWait(
    __gm__ uint32_t* gmXPtr, uint32_t strideElems, uint32_t strideBytes, uint16_t strideBlk,
    uint32_t cFirst, uint32_t totalChunks, uint32_t pfLim, uint32_t rdLim,
    uint32_t& loadedUpTo, uint32_t& loadSlot, uint32_t& readyUpTo, uint32_t& readySlot, bool* slotBusy)
{
    while (loadedUpTo < totalChunks && loadedUpTo < pfLim) {
        if (slotBusy[loadSlot]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(static_cast<int32_t>(loadSlot));
            AscendC::PipeBarrier<PIPE_MTE2>();
            slotBusy[loadSlot] = false;
        }
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(loadSlot * strideBytes)),
                        reinterpret_cast<__gm__ void*>(gmXPtr + static_cast<uint64_t>(cFirst + loadedUpTo) * strideElems),
                        0, 1U, strideBlk, 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(static_cast<int32_t>(loadSlot));
        ++loadedUpTo;
        loadSlot = (loadSlot + 1U) & 3U;
    }
    while (readyUpTo < rdLim) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(static_cast<int32_t>(readySlot));
        ++readyUpTo;
        readySlot = (readySlot + 1U) & 3U;
    }
}

__aicore__ inline void Rb2PreloadAndEmitIdx(
    __gm__ uint32_t* gmXPtr, __gm__ int32_t* gmIdxPtr,
    uint32_t win, uint32_t stride, uint32_t strideElems, uint32_t strideBytes, uint16_t strideBlk,
    uint32_t cFirst, uint32_t loadedUpTo, uint32_t wIdxStart, uint32_t myIdxW, uint32_t maxIdxW,
    uint32_t& idxDoneW, bool& idxBusy)
{
    for (uint32_t c = 0U; c < loadedUpTo; ++c) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(c * strideBytes)),
                        reinterpret_cast<__gm__ void*>(gmXPtr + static_cast<uint64_t>(cFirst + c) * strideElems),
                        0, 1U, strideBlk, 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(static_cast<int32_t>(c));
    }
    if (myIdxW > 0U) {
        set_mask_norm();
        BuildArangeI32Fast64(131072U, 0, win, true);
        EmitRb2IdxChunk(
            gmIdxPtr, reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(131072U)),
            reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(135424U)), 135424U,
            win, stride, wIdxStart, myIdxW, maxIdxW, idxDoneW, idxBusy);
    }
}

__aicore__ inline void Rb2RunLoops(
    __gm__ uint32_t* gmXPtr, __gm__ uint32_t* gmOutPtr, __gm__ int32_t* gmIdxPtr,
    uint32_t win, uint32_t stride, uint32_t strideElems, uint32_t strideBytes, uint16_t strideBlk,
    uint32_t cFirst, uint32_t totalChunks, uint32_t hEnd, uint32_t wIdxStart, uint32_t myIdxW, uint32_t maxIdxW,
    uint32_t& loadedUpTo, uint32_t& loadSlot, uint32_t& readyUpTo, uint32_t& readySlot,
    uint32_t& h, uint32_t& s0, bool* slotBusy, uint32_t& idxDoneW, bool& idxBusy)
{
    while (h < hEnd) {
        const uint32_t c0 = (h >> 1U) - cFirst;
        Rb2PrefetchAndWait(
            gmXPtr, strideElems, strideBytes, strideBlk, cFirst, totalChunks,
            (h + 1U < hEnd) ? (c0 + 4U) : (c0 + 1U), (h + 1U < hEnd) ? (c0 + 2U) : (c0 + 1U),
            loadedUpTo, loadSlot, readyUpTo, readySlot, slotBusy);
        Rb2StepOut(gmOutPtr, strideElems, strideBytes, strideBlk,
                   static_cast<uint16_t>(strideElems >> 2U), cFirst, totalChunks, hEnd, h, s0, slotBusy);
    }
    while (idxDoneW < myIdxW) {
        const uint32_t prev = idxDoneW;
        EmitRb2IdxChunk(
            gmIdxPtr, reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(131072U)),
            reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(135424U)), 135424U,
            win, stride, wIdxStart, myIdxW, maxIdxW, idxDoneW, idxBusy);
        if (idxDoneW <= prev) {
            break;
        }
    }
}

__aicore__ inline void SlabReuseBatchLoop(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, AscendC::LocalTensor<int32_t>& ubBaseWin,
    AscendC::LocalTensor<int32_t>& ubIdx0, AscendC::LocalTensor<int32_t>& ubIdx1, const uint32_t* idxOff,
    uint32_t win, uint32_t stride, uint32_t winElems, uint32_t strideElems,
    uint32_t pStart, uint32_t myP, uint32_t maxSlabW, uint32_t maxIdxW,
    uint32_t totalIdxChunks, uint32_t& idxChunkId, uint32_t& idxDoneW, bool* idxBusy)
{
    uint32_t wDone = 0U;
    while (wDone < myP) {
        const uint32_t curW = ((myP - wDone) < maxSlabW) ? (myP - wDone) : maxSlabW;
        if (wDone > 0U) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                            reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(pStart + wDone) * strideElems),
                            0, 1U, static_cast<uint16_t>(((curW - 1U) * strideElems + winElems) >> 3U), 0U, 0U);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        uint32_t nextIdxTrigger = maxIdxW;
        for (uint32_t lw = 0U; lw < curW; ++lw) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(out) + static_cast<uint64_t>(pStart + wDone + lw) * winElems),
                            reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(lw * strideElems * 4U)),
                            0, 1U, static_cast<uint16_t>(winElems >> 3U), 0U, 0U);
            if ((lw + 1U == nextIdxTrigger || lw + 1U == curW) && idxDoneW < myP) {
                nextIdxTrigger += maxIdxW;
                EmitSlabIdxDbuf(reinterpret_cast<__gm__ int32_t*>(index), ubBaseWin, ubIdx0, ubIdx1, idxOff,
                                win, stride, pStart, myP, maxIdxW, totalIdxChunks, idxChunkId, idxDoneW, idxBusy);
            }
        }
        wDone += curW;
        if (wDone < myP) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
    }
}

}  // namespace NsSlidingWindowGather

#endif  // SWG_D1_HELPERS_H
