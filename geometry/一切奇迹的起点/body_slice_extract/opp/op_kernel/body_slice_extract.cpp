/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define QJ_OPP_BUILD
#include "body_slice_extract_kernel.h"

extern "C" __global__ __aicore__ void body_slice_extract(
    GM_ADDR x, GM_ADDR starts, GM_ADDR sizes, GM_ADDR steps, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)sizes;
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    kunit_bs::BsSliceDesc desc{};
    desc.batch = tilingData.batch;
    desc.inD0 = tilingData.inD0;
    desc.inD1 = tilingData.inD1;
    desc.inD2 = tilingData.inD2;
    desc.outS0 = tilingData.outS0;
    desc.outS1 = tilingData.outS1;
    desc.outS2 = tilingData.outS2;
    desc.dispatchMode = tilingData.dispatchMode;
    desc.padBits = tilingData.padBits;
    desc.isPad = (tilingData.isPad != 0U);
    desc.isFp16 = (tilingData.isFp16 != 0U);
    kunit_bs::BsDispatchKernel(x, starts, steps, y, desc);
}
