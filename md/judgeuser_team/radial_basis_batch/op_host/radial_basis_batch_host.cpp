/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_host.h"
#include "radial_basis_batch_tiling.h"

extern "C" void run_kernel(
    GM_ADDR d, const TensorGroupInfo& info_d,
    GM_ADDR idx, const TensorGroupInfo& info_idx,
    GM_ADDR rbf, const TensorGroupInfo& info_rbf,
    int64_t availableCoreNum, aclrtStream stream,
    float r_c, float r_min, int64_t N_b, int64_t p);

int LaunchRadialBasisBatch(
    void* d, void* idx, void* rbf,
    int64_t b, int64_t n, int64_t k, int32_t dtype,
    float rc, float rmin, int64_t nb, int64_t p,
    int64_t availableCoreNum, aclrtStream stream)
{
    rbf_tiling::Params params;
    if (!rbf_tiling::ValidateAndCompute(b, n, k, dtype, rc, rmin, nb, p, availableCoreNum, params)) return -1;
    if (d == nullptr || idx == nullptr || rbf == nullptr || stream == nullptr || availableCoreNum <= 0) return -1;
    const int64_t inShape[3] = {b, n, k};
    const int64_t outShape[4] = {b, n, k, nb};
    const TensorInfo dInfo{inShape, 3, dtype};
    const TensorInfo iInfo{inShape, 3, 5};
    const TensorInfo oInfo{outShape, 4, dtype};
    const TensorGroupInfo dG{&dInfo, 1}, iG{&iInfo, 1}, oG{&oInfo, 1};
    run_kernel(
        reinterpret_cast<GM_ADDR>(d), dG,
        reinterpret_cast<GM_ADDR>(idx), iG,
        reinterpret_cast<GM_ADDR>(rbf), oG,
        availableCoreNum, stream, rc, rmin, nb, p);
    return 0;
}
