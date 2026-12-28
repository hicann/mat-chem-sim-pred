/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_BS_SCALAR_H
#define KUNIT_BS_SCALAR_H

#include "kunit_bs_common.h"

namespace kunit_bs {

#if defined(__CCE_AICORE__) && !defined(__DAV_C220_CUBE__) && !defined(__DAV_C310_CUBE__)
#if !defined(__DAV_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void BsEmitPadRow(
    __gm__ uint8_t* yRow, __ubuf__ uint8_t* ubBuf, int64_t rowBytes, uint32_t padBits, bool isFp16)
{
    __ubuf__ uint32_t* ubW = reinterpret_cast<__ubuf__ uint32_t*>(ubBuf);
    int64_t off = 0LL;
    while (off < rowBytes) {
        int64_t rem = rowBytes - off;
        uint32_t cur = (rem > static_cast<int64_t>(kSlotBytes)) ? kSlotBytes : static_cast<uint32_t>(rem);
        BsFillUbWords(ubW, cur, padBits);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        BsStoreUbExact(yRow + off, ubBuf, cur, isFp16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        off += static_cast<int64_t>(cur);
    }
}

static __aicore__ inline void BsCopyContigRow(
    const __gm__ uint8_t* src, __gm__ uint8_t* yRow, __ubuf__ uint8_t* ubBuf, int64_t rowBytes, bool isFp16)
{
    int64_t off = 0LL;
    while (off < rowBytes) {
        int64_t rem = rowBytes - off;
        uint32_t cur = (rem > static_cast<int64_t>(kSlotBytes)) ? kSlotBytes : static_cast<uint32_t>(rem);
        BsLoadUbExact(ubBuf, src + off, cur);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        BsStoreUbExact(yRow + off, ubBuf, cur, isFp16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        off += static_cast<int64_t>(cur);
    }
}

template <typename ElemT>
static __aicore__ inline void BsGatherTypedChunk(
    const __gm__ ElemT* xRow, __ubuf__ ElemT* ubOut,
    int64_t colStart, int64_t count, const BsAxisPlan& ax2, ElemT padElem)
{
    uint64_t lastCl = ~0ULL;
#pragma unroll(1)
    for (int64_t k = 0LL; k < count; ++k) {
        int64_t i2 = colStart + k;
        if (i2 < ax2.validBeg || i2 >= ax2.validEnd) {
            ubOut[k] = padElem;
            continue;
        }
        int64_t x2 = ax2.effStart + i2 * ax2.effStep;
        uint64_t cl = reinterpret_cast<uint64_t>(xRow + x2) & ~127ULL;
        if (cl != lastCl) {
            dcci(reinterpret_cast<__gm__ uint64_t*>(cl), SINGLE_CACHE_LINE, CACHELINE_OUT);
            lastCl = cl;
        }
        ubOut[k] = xRow[x2];
    }
}

static __aicore__ inline void BsEmitStridedRow(
    const __gm__ uint8_t* xRow, __gm__ uint8_t* yRow, __ubuf__ uint8_t* ubBuf,
    const BsSliceDesc& desc, const BsAxisPlan& ax2, int64_t elemBytes, int64_t capElems)
{
    const uint16_t padHalf = static_cast<uint16_t>(desc.padBits & 0xFFFFU);
    int64_t col = 0LL;
    while (col < desc.outS2) {
        int64_t cn = desc.outS2 - col;
        if (cn > capElems) {
            cn = capElems;
        }
        if (!desc.isFp16) {
            BsGatherTypedChunk<uint32_t>(
                reinterpret_cast<const __gm__ uint32_t*>(xRow),
                reinterpret_cast<__ubuf__ uint32_t*>(ubBuf),
                col, cn, ax2, desc.padBits);
        } else {
            BsGatherTypedChunk<uint16_t>(
                reinterpret_cast<const __gm__ uint16_t*>(xRow),
                reinterpret_cast<__ubuf__ uint16_t*>(ubBuf),
                col, cn, ax2, padHalf);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        BsStoreUbExact(yRow + col * elemBytes, ubBuf, static_cast<uint32_t>(cn * elemBytes), desc.isFp16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        col += cn;
    }
}

static __aicore__ inline void BsLoadBatchAxes(
    const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    int64_t b, const BsSliceDesc& desc, BsAxisPlan axes[3])
{
    BsDcciSpan(startsGm + b * 3LL, 12U);
    BsDcciSpan(stepsGm + b * 3LL, 12U);
    BsResolveAxis(startsGm[b * 3LL + 0LL], stepsGm[b * 3LL + 0LL], desc.inD0, desc.outS0, desc.isPad, axes[0]);
    BsResolveAxis(startsGm[b * 3LL + 1LL], stepsGm[b * 3LL + 1LL], desc.inD1, desc.outS1, desc.isPad, axes[1]);
    BsResolveAxis(startsGm[b * 3LL + 2LL], stepsGm[b * 3LL + 2LL], desc.inD2, desc.outS2, desc.isPad, axes[2]);
}

static __aicore__ inline bool BsRowIsOob(int64_t i0, int64_t i1, const BsAxisPlan axes[3])
{
    bool oob0 = (i0 < axes[0].validBeg || i0 >= axes[0].validEnd);
    bool oob1 = (i1 < axes[1].validBeg || i1 >= axes[1].validEnd);
    bool empty2 = (axes[2].validBeg >= axes[2].validEnd);
    return oob0 || oob1 || empty2;
}

static __aicore__ __attribute__((noinline)) void BsProcessScalarRange(
    const __gm__ uint8_t* xGm, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* ubSlot0, __ubuf__ uint8_t* ubSlot1,
    const BsSliceDesc& desc, int64_t rowLo, int64_t rowHi)
{
    const int64_t elemBytes = desc.isFp16 ? 2LL : 4LL;
    const int64_t s12 = desc.outS0 * desc.outS1;
    if (rowLo >= rowHi || elemBytes == 0LL || s12 == 0LL || desc.outS1 == 0LL) {
        return;
    }
    const int64_t rowBytes = desc.outS2 * elemBytes;
    const int64_t capElems = static_cast<int64_t>(kSlotBytes) / elemBytes;
    const int64_t d23 = desc.inD1 * desc.inD2;
    const int64_t d123 = desc.inD0 * d23;
    int64_t prevB = -1LL;
    BsAxisPlan axes[3] = {{0LL, 1LL, 0LL, 0LL}, {0LL, 1LL, 0LL, 0LL}, {0LL, 1LL, 0LL, 0LL}};
#pragma unroll(1)
    for (int64_t r = rowLo; r < rowHi; ++r) {
        int64_t b = r / s12;
        int64_t rem = r - b * s12;
        int64_t i0 = rem / desc.outS1;
        int64_t i1 = rem - i0 * desc.outS1;
        if (b != prevB) {
            prevB = b;
            BsLoadBatchAxes(startsGm, stepsGm, b, desc, axes);
        }
        __gm__ uint8_t* yRow = yGm + r * rowBytes;
        if (BsRowIsOob(i0, i1, axes)) {
            BsEmitPadRow(yRow, ubSlot1, rowBytes, desc.padBits, desc.isFp16);
            continue;
        }
        int64_t x0 = axes[0].effStart + i0 * axes[0].effStep;
        int64_t x1 = axes[1].effStart + i1 * axes[1].effStep;
        const __gm__ uint8_t* xRow = xGm + (b * d123 + x0 * d23 + x1 * desc.inD2) * elemBytes;
        bool contig = (axes[2].effStep == 1LL && axes[2].validBeg == 0LL && axes[2].validEnd == desc.outS2);
        if (contig) {
            BsCopyContigRow(xRow + axes[2].effStart * elemBytes, yRow, ubSlot0, rowBytes, desc.isFp16);
        } else {
            BsEmitStridedRow(xRow, yRow, ubSlot1, desc, axes[2], elemBytes, capElems);
        }
    }
}

static __aicore__ inline void BsRunGeneralSlice(
    const __gm__ uint8_t* xGm, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint8_t* yGm, __ubuf__ uint8_t* ubSlot0, __ubuf__ uint8_t* ubSlot1, const BsSliceDesc& desc)
{
    const uint32_t tid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t ntid = static_cast<uint32_t>(AscendC::GetBlockNum());
    const int64_t ntid64 = static_cast<int64_t>(ntid);
    if (ntid64 == 0LL) {
        return;
    }
    const int64_t elemBytes = desc.isFp16 ? 2LL : 4LL;
    const int64_t s12 = desc.outS0 * desc.outS1;
    int64_t rowLo = 0LL;
    int64_t rowHi = 0LL;
    if (((desc.outS2 * elemBytes) & 31LL) != 0LL && ntid > 1U) {
        int64_t bq = desc.batch / ntid64;
        int64_t br = desc.batch % ntid64;
        int64_t tid64 = static_cast<int64_t>(tid);
        int64_t bLo = tid64 * bq + ((tid64 < br) ? tid64 : br);
        int64_t bHi = bLo + bq + ((tid64 < br) ? 1LL : 0LL);
        rowLo = bLo * s12;
        rowHi = bHi * s12;
    } else {
        int64_t totRows = desc.batch * s12;
        int64_t q = totRows / ntid64;
        int64_t rem = totRows % ntid64;
        int64_t tid64 = static_cast<int64_t>(tid);
        rowLo = tid64 * q + ((tid64 < rem) ? tid64 : rem);
        rowHi = rowLo + q + ((tid64 < rem) ? 1LL : 0LL);
    }
    BsProcessScalarRange(xGm, startsGm, stepsGm, yGm, ubSlot0, ubSlot1, desc, rowLo, rowHi);
}

#endif
#endif

}

#endif
