/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Direct-launch C ABI for periodic fixed-K neighbor list construction (FP32 pos/box/dist, INT32 idx/num).
 *
 * @param pos              Device pointer to Cartesian coordinates [B, N, 3] (FP32).
 * @param box              Device pointer to periodic cell vectors [B, 3, 3] (FP32, row-major).
 * @param idx              Device pointer to neighbor indices [B, N, K] (INT32, -1 for empty slots).
 * @param dist             Device pointer to minimum-image distances [B, N, K] (FP32, +inf for empty slots).
 * @param num              Device pointer to valid neighbor counts [B, N] (INT32).
 * @param batchSize        Batch count B in [1, 4096].
 * @param numAtoms         Atoms per configuration N in [1, 100000].
 * @param kMax             Fixed neighbor slot capacity K in [1, 128].
 * @param rCut             Cutoff radius r_cut in [3.0, 8.0] (strict d < r_cut).
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnNeighborListPbcFixedK(
    void* pos, void* box, void* idx, void* dist, void* num,
    int64_t batchSize, int64_t numAtoms, int64_t kMax,
    float rCut, int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
