/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_list_pbc_fixed_k_host.h"
#include "neighbor_list_pbc_fixed_k_tiling.h"

int LaunchNeighborListPbcFixedK(
    void* pos, void* box, void* idx, void* dist, void* num,
    int64_t b, int64_t n, float rCut, int64_t k,
    int64_t availableCoreNum, aclrtStream stream)
{
    nl_tiling::Params p;
    if (!nl_tiling::ValidateAndCompute(b, n, 3, b, 3, 3, rCut, k, availableCoreNum, p)) return -1;
    if (!pos || !box || !idx || !dist || !num || !stream || availableCoreNum <= 0) return -1;
    const int64_t pS[3] = {b, n, 3}, bS[3] = {b, 3, 3}, oS[3] = {b, n, k}, nS[2] = {b, n};
    const TensorInfo pI{pS, 3, 0}, bI{bS, 3, 0}, iI{oS, 3, 5}, dI{oS, 3, 0}, nI{nS, 2, 5};
    const TensorGroupInfo pG{&pI, 1}, bG{&bI, 1}, iG{&iI, 1}, dG{&dI, 1}, nG{&nI, 1};
    run_kernel(
        reinterpret_cast<GM_ADDR>(pos), pG,
        reinterpret_cast<GM_ADDR>(box), bG,
        reinterpret_cast<GM_ADDR>(idx), iG,
        reinterpret_cast<GM_ADDR>(dist), dG,
        reinterpret_cast<GM_ADDR>(num), nG,
        availableCoreNum, stream, rCut, k);
    return 0;
}
