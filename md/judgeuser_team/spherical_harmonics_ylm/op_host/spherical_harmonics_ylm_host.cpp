/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_host.h"
#include "spherical_harmonics_ylm_tiling.h"

extern "C" void run_kernel(
    GM_ADDR direction,
    const TensorGroupInfo& info_direction,
    GM_ADDR ylm,
    const TensorGroupInfo& info_ylm,
    int64_t availableCoreNum,
    aclrtStream stream,
    int64_t lmax);

int LaunchSphericalHarmonicsYlm(
    void* direction,
    int64_t b,
    int64_t n,
    int64_t k,
    void* ylm,
    int64_t lmax,
    int64_t availableCoreNum,
    aclrtStream stream)
{
    ylm_tiling::Params params;
    if (!ylm_tiling::ValidateAndCompute(b, n, k, 3, lmax, availableCoreNum, params)) {
        return -1;
    }
    if (direction == nullptr || ylm == nullptr || stream == nullptr || availableCoreNum <= 0) {
        return -1;
    }
    const int64_t dShape[4] = {params.b, params.n, params.k, 3};
    const int64_t yShape[4] = {params.b, params.n, params.k, static_cast<int64_t>(params.outC)};
    const TensorInfo dInfo{dShape, 4, 0};
    const TensorInfo yInfo{yShape, 4, 0};
    const TensorGroupInfo dGroup{&dInfo, 1};
    const TensorGroupInfo yGroup{&yInfo, 1};
    run_kernel(
        reinterpret_cast<GM_ADDR>(direction), dGroup,
        reinterpret_cast<GM_ADDR>(ylm), yGroup,
        availableCoreNum, stream, lmax);
    return 0;
}
