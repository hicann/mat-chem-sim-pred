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
 * Direct-launch C ABI for fused MeshGraphNet edge-to-node message passing (FP32 features, INT32 edge_index).
 *
 * @param node             Device pointer to node features [N, dn] (FP32).
 * @param edgeIndex        Device pointer to edge connectivity [2, E] (INT32, row 0 = src, row 1 = dst).
 * @param edgeAttr         Device pointer to edge features [E, de] (FP32).
 * @param we               Device pointer to edge MLP weights [2*dn + de, de] (FP32).
 * @param be               Device pointer to edge MLP bias [de] (FP32).
 * @param wn               Device pointer to node MLP weights [dn + de, dn] (FP32).
 * @param bn               Device pointer to node MLP bias [dn] (FP32).
 * @param nodeOut          Device pointer to updated node features [N, dn] (FP32).
 * @param edgeOut          Device pointer to updated edge features [E, de] (FP32).
 * @param numNodes         Node count N in [1, 1048576].
 * @param numEdges         Edge count E in [0, 4194304].
 * @param dn               Node feature dimension in [1, 256].
 * @param de               Edge feature dimension in [1, 256].
 * @param act              Activation enum: 0 = ReLU, 1 = tanh.
 * @param residual         Whether to add input node features as a residual connection.
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnMeshEdgeMessagePassing(
    void* node, void* edgeIndex, void* edgeAttr,
    void* we, void* be, void* wn, void* bn,
    void* nodeOut, void* edgeOut,
    int64_t numNodes, int64_t numEdges, int64_t dn, int64_t de,
    int64_t act, bool residual,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
