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
 * Direct-launch C ABI for lexicographical edge-index coalescing and attribute summation.
 *
 * @param src              Device pointer to source node indices [K] (INT32).
 * @param dst              Device pointer to target node indices [K] (INT32).
 * @param attr             Optional device pointer to edge attributes [K, d] (FP32, nullptr if attrDim == 0).
 * @param outSrc           Device pointer to sorted unique source indices [K'] (INT32).
 * @param outDst           Device pointer to sorted unique target indices [K'] (INT32).
 * @param outAttr          Optional device pointer to summed attributes [K', d] (FP32, nullptr if attrDim == 0).
 * @param inverse          Device pointer to edge-to-group inverse mapping [K] (INT32).
 * @param numEdges         Number of input edges K in [0, 8388608].
 * @param outUniqueEdges   Known unique edge count K' in [0, K] (0 if not pre-specified).
 * @param attrDim          Attribute feature dimension d in [0, 256] (0 = index-only coalesce).
 * @param numNodes         Upper bound on node IDs in [1, 1048576].
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnEdgeIndexCoalesce(
    void* src, void* dst, void* attr,
    void* outSrc, void* outDst, void* outAttr, void* inverse,
    int64_t numEdges, int64_t outUniqueEdges, int64_t attrDim, int64_t numNodes,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
