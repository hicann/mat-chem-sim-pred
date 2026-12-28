/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "patch_embed_overlap_host.h"
#include "patch_embed_overlap_tiling.h"

int LaunchPatchEmbedOverlap(
    void* x, int64_t b, int64_t c, int64_t l, void* z, void* padMask,
    int64_t patchLen, int64_t stride, const char* pad,
    int64_t availableCoreNum, aclrtStream stream)
{
    peo_tiling::Params params;
    if (!peo_tiling::ValidateAndCompute(b, c, l, patchLen, stride, pad, availableCoreNum, params)) {
        return -1;
    }
    if (x == nullptr || z == nullptr || padMask == nullptr || stream == nullptr || availableCoreNum <= 0) {
        return -1;
    }
    const int64_t xShape[3] = {params.b, params.c, params.l};
    const int64_t zShape[4] = {params.b, params.c, params.p, params.patchLen};
    const int64_t mShape[3] = {params.b, params.c, params.p};
    const TensorInfo xInfo{xShape, 3, 0};
    const TensorInfo zInfo{zShape, 4, 0};
    const TensorInfo mInfo{mShape, 3, 1};
    const TensorGroupInfo xGroup{&xInfo, 1};
    const TensorGroupInfo zGroup{&zInfo, 1};
    const TensorGroupInfo mGroup{&mInfo, 1};
    run_kernel(
        reinterpret_cast<GM_ADDR>(x), xGroup, reinterpret_cast<GM_ADDR>(z), zGroup,
        reinterpret_cast<GM_ADDR>(padMask), mGroup, availableCoreNum, stream,
        params.patchLen, params.stride, (params.padLast != 0U) ? "last" : "zero");
    return 0;
}
