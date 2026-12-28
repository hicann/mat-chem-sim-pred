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

#include "acl/acl.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Direct-launch C ABI for Bessel radial basis functions fused with polynomial cutoff envelope.
 *
 * @param d                Device pointer to neighbor distances [B, N, K] (ACL_FLOAT or ACL_FLOAT16).
 * @param idx              Device pointer to neighbor indices [B, N, K] (INT32, -1 for empty slots).
 * @param rbf              Device pointer to output features [B, N, K, N_b] (same dtype as d).
 * @param batchSize        Batch count B (> 0).
 * @param numAtoms         Atoms per sample N (> 0).
 * @param numNeighbors     Neighbors per atom K in [1, 128].
 * @param dtype            Input/output floating-point type (ACL_FLOAT or ACL_FLOAT16).
 * @param rC               Cutoff radius r_c in [3.0, 8.0].
 * @param rMin             Lower clamp radius r_min in [0.5, 2.0] with r_c - r_min >= 1.0.
 * @param numBasis         Number of Bessel basis functions N_b in [1, 16].
 * @param pOrder           Polynomial cutoff order p in {4, 5}.
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on failure.
 */
int32_t aclnnRadialBasisBatch(
    void* d, void* idx, void* rbf,
    int64_t batchSize, int64_t numAtoms, int64_t numNeighbors,
    aclDataType dtype, float rC, float rMin, int64_t numBasis, int64_t pOrder,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
