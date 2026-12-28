/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kunit_bs_block.h"
#include "kunit_bs_common.h"
#include "kunit_bs_scalar.h"
#include "kunit_bs_tiny.h"

#ifndef QJ_OPP_BUILD
#include "../op_host/body_slice_extract_tiling.h"
#endif

namespace kunit_bs {

static __aicore__ inline void BsDispatchKernel(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const BsSliceDesc& desc)
{
    (void)x;
    (void)starts;
    (void)steps;
    (void)y;
    (void)desc;
#if defined(__CCE_AICORE__) && !defined(__DAV_C220_CUBE__) && !defined(__DAV_C310_CUBE__)
#if !defined(__DAV_CUBE__) && !defined(ASCENDC_CPU_DEBUG)
    if (desc.dispatchMode == kModeNoop || desc.batch <= 0LL) {
        return;
    }
    if (desc.outS0 <= 0LL || desc.outS1 <= 0LL || desc.outS2 <= 0LL) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 2U * kSlotBytes);
    AscendC::LocalTensor<uint32_t> slot0 = workBuf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> slot1 = slot0[kSlotWords];
    __ubuf__ uint8_t* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(slot0.GetPhyAddr());
    __ubuf__ uint8_t* ub1 = reinterpret_cast<__ubuf__ uint8_t*>(slot1.GetPhyAddr());
    const __gm__ int32_t* stPtr = reinterpret_cast<const __gm__ int32_t*>(starts);
    const __gm__ int32_t* spPtr = reinterpret_cast<const __gm__ int32_t*>(steps);
    if (desc.dispatchMode == kModeTiny) {
        BsRunTinySlice(
            reinterpret_cast<const __gm__ uint32_t*>(x), stPtr, spPtr,
            reinterpret_cast<__gm__ uint32_t*>(y), ub0, desc);
        return;
    }
    if (desc.dispatchMode == kModeBlock) {
        BsRunBlockCopy(
            reinterpret_cast<__gm__ uint32_t*>(x), stPtr, spPtr,
            reinterpret_cast<__gm__ uint32_t*>(y), slot0, slot1, desc);
        return;
    }
    BsRunGeneralSlice(
        reinterpret_cast<const __gm__ uint8_t*>(x), stPtr, spPtr,
        reinterpret_cast<__gm__ uint8_t*>(y), ub0, ub1, desc);
#endif
#endif
}

}

#ifndef QJ_OPP_BUILD
extern "C" __global__ __aicore__ void body_slice_extract_kernel(
    GM_ADDR x, GM_ADDR starts, GM_ADDR sizes, GM_ADDR steps, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)sizes;
    (void)workspace;
    const auto* cfg = reinterpret_cast<const __gm__ bs_tiling::BsTilingParams*>(tiling);
    kunit_bs::BsSliceDesc desc{};
    desc.batch = cfg->batch;
    desc.inD0 = cfg->inD0;
    desc.inD1 = cfg->inD1;
    desc.inD2 = cfg->inD2;
    desc.outS0 = cfg->outS0;
    desc.outS1 = cfg->outS1;
    desc.outS2 = cfg->outS2;
    desc.dispatchMode = cfg->dispatchMode;
    desc.padBits = cfg->padBits;
    desc.isPad = (cfg->isPad != 0U);
    desc.isFp16 = (cfg->isFp16 != 0U);
    kunit_bs::BsDispatchKernel(x, starts, steps, y, desc);
}
#endif
