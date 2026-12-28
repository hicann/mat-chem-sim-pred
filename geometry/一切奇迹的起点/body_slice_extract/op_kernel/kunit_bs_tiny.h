/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_BS_TINY_H
#define KUNIT_BS_TINY_H

#include "kunit_bs_common.h"

namespace kunit_bs {

#if defined(__CCE_AICORE__) && !defined(__DAV_C220_CUBE__) && !defined(__DAV_C310_CUBE__)
#if !defined(__DAV_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void BsTinyCopyFromUb(
    const __ubuf__ uint32_t* srcUb, __ubuf__ uint32_t* dstUb,
    const BsSliceDesc& desc, const BsAxisPlan axes[3])
{
    const int64_t d12 = desc.inD1 * desc.inD2;
    const int64_t s12 = desc.outS1 * desc.outS2;
#pragma unroll(1)
    for (int64_t i0 = axes[0].validBeg; i0 < axes[0].validEnd; ++i0) {
        int64_t pIn = (axes[0].effStart + i0 * axes[0].effStep) * d12;
        int64_t pOut = i0 * s12;
#pragma unroll(1)
        for (int64_t i1 = axes[1].validBeg; i1 < axes[1].validEnd; ++i1) {
            int64_t rIn = pIn + (axes[1].effStart + i1 * axes[1].effStep) * desc.inD2;
            int64_t rOut = pOut + i1 * desc.outS2;
#pragma unroll(1)
            for (int64_t i2 = axes[2].validBeg; i2 < axes[2].validEnd; ++i2) {
                dstUb[rOut + i2] = srcUb[rIn + axes[2].effStart + i2 * axes[2].effStep];
            }
        }
    }
}

static __aicore__ inline void BsTinyCopyRowGm(
    const __gm__ uint32_t* xGm, __ubuf__ uint32_t* dstUb,
    int64_t rIn, int64_t rOut, const BsAxisPlan& ax2, uint64_t& lastCl)
{
#pragma unroll(1)
    for (int64_t i2 = ax2.validBeg; i2 < ax2.validEnd; ++i2) {
        int64_t idx = rIn + ax2.effStart + i2 * ax2.effStep;
        uint64_t cl = reinterpret_cast<uint64_t>(xGm + idx) & ~127ULL;
        if (cl != lastCl) {
            dcci(reinterpret_cast<__gm__ uint64_t*>(cl), SINGLE_CACHE_LINE, CACHELINE_OUT);
            lastCl = cl;
        }
        dstUb[rOut + i2] = xGm[idx];
    }
}

static __aicore__ inline void BsTinyCopyFromGm(
    const __gm__ uint32_t* xGm, __ubuf__ uint32_t* dstUb,
    const BsSliceDesc& desc, const BsAxisPlan axes[3])
{
    const int64_t d12 = desc.inD1 * desc.inD2;
    const int64_t s12 = desc.outS1 * desc.outS2;
    uint64_t lastCl = ~0ULL;
#pragma unroll(1)
    for (int64_t i0 = axes[0].validBeg; i0 < axes[0].validEnd; ++i0) {
        int64_t pIn = (axes[0].effStart + i0 * axes[0].effStep) * d12;
        int64_t pOut = i0 * s12;
#pragma unroll(1)
        for (int64_t i1 = axes[1].validBeg; i1 < axes[1].validEnd; ++i1) {
            int64_t rIn = pIn + (axes[1].effStart + i1 * axes[1].effStep) * desc.inD2;
            int64_t rOut = pOut + i1 * desc.outS2;
            BsTinyCopyRowGm(xGm, dstUb, rIn, rOut, axes[2], lastCl);
        }
    }
}

static __aicore__ inline void BsTinyCommitOut(
    __gm__ uint32_t* yGm, __ubuf__ uint32_t* dstUb, uint32_t outBytes)
{
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    BsStoreUbExact(
        reinterpret_cast<__gm__ uint8_t*>(yGm),
        reinterpret_cast<__ubuf__ uint8_t*>(dstUb),
        outBytes, false);
}

static __aicore__ inline bool BsTinyPrefetchAndResolve(
    const __gm__ uint32_t* xGm, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __ubuf__ int32_t* metaUb, __ubuf__ uint32_t* srcUb, const BsSliceDesc& desc, BsAxisPlan axes[3])
{
    copy_gm_to_ubuf_align_b32(metaUb, const_cast<__gm__ int32_t*>(startsGm), 0, 1, 12U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(metaUb + 8, const_cast<__gm__ int32_t*>(stepsGm), 0, 1, 12U, 0, 0, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    const int64_t inElems = desc.inD0 * desc.inD1 * desc.inD2;
    const bool preloadX = (inElems <= 2048LL);
    if (preloadX) {
        uint16_t blks = static_cast<uint16_t>((inElems + 7LL) >> 3U);
        copy_gm_to_ubuf(srcUb, const_cast<__gm__ uint32_t*>(xGm), 0, 1, blks, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    BsResolveAxis(metaUb[0], metaUb[8], desc.inD0, desc.outS0, desc.isPad, axes[0]);
    BsResolveAxis(metaUb[1], metaUb[9], desc.inD1, desc.outS1, desc.isPad, axes[1]);
    BsResolveAxis(metaUb[2], metaUb[10], desc.inD2, desc.outS2, desc.isPad, axes[2]);
    return preloadX;
}

static __aicore__ inline void BsRunTinySlice(
    const __gm__ uint32_t* xGm, const __gm__ int32_t* startsGm, const __gm__ int32_t* stepsGm,
    __gm__ uint32_t* yGm, __ubuf__ uint8_t* workBase, const BsSliceDesc& desc)
{
    const uint32_t outBytes = static_cast<uint32_t>(desc.outS0 * desc.outS1 * desc.outS2) * 4U;
    __ubuf__ int32_t* metaUb = reinterpret_cast<__ubuf__ int32_t*>(workBase);
    __ubuf__ uint32_t* dstUb = reinterpret_cast<__ubuf__ uint32_t*>(workBase + 256U);
    __ubuf__ uint32_t* srcUb = reinterpret_cast<__ubuf__ uint32_t*>(workBase + 4608U);
    BsAxisPlan axes[3];
    const bool preloadX = BsTinyPrefetchAndResolve(xGm, startsGm, stepsGm, metaUb, srcUb, desc, axes);
    if (desc.isPad) {
        BsFillUbWords(dstUb, outBytes, desc.padBits);
        bool empty = (axes[0].validBeg >= axes[0].validEnd || axes[1].validBeg >= axes[1].validEnd ||
                      axes[2].validBeg >= axes[2].validEnd);
        if (empty) {
            if (preloadX) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
            }
            BsTinyCommitOut(yGm, dstUb, outBytes);
            return;
        }
    }
    if (preloadX) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
        BsTinyCopyFromUb(srcUb, dstUb, desc, axes);
    } else {
        BsTinyCopyFromGm(xGm, dstUb, desc, axes);
    }
    BsTinyCommitOut(yGm, dstUb, outBytes);
}

#endif
#endif

}

#endif
