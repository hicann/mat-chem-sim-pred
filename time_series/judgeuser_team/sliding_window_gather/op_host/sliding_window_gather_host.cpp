/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_host.h"
#include "sliding_window_gather_tiling.h"

int LaunchSlidingWindowGather(
    void* x, int64_t n, int64_t c, void* out, void* index,
    int64_t win, int64_t stride, int64_t dilation,
    int64_t availableCoreNum, aclrtStream stream)
{
    swg_tiling::Params params;
    if (!swg_tiling::ValidateAndCompute(n, c, win, stride, dilation, availableCoreNum, params)) {
        return -1;
    }
    if (params.p == 0) {
        return 0;
    }
    if (x == nullptr || out == nullptr || index == nullptr || stream == nullptr || availableCoreNum <= 0) {
        return -1;
    }
    const int64_t xShape[2] = {params.n, params.c};
    const int64_t outShape[3] = {params.p, params.win, params.c};
    const int64_t idxShape[2] = {params.p, params.win};
    const TensorInfo xInfo{xShape, 2, 0};
    const TensorInfo outInfo{outShape, 3, 0};
    const TensorInfo idxInfo{idxShape, 2, 5};
    const TensorGroupInfo xGroup{&xInfo, 1};
    const TensorGroupInfo outGroup{&outInfo, 1};
    const TensorGroupInfo idxGroup{&idxInfo, 1};
    run_kernel(
        reinterpret_cast<GM_ADDR>(x), xGroup, reinterpret_cast<GM_ADDR>(out), outGroup,
        reinterpret_cast<GM_ADDR>(index), idxGroup, availableCoreNum, stream,
        params.win, params.stride, params.dilation);
    return 0;
}
