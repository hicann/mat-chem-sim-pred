/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_REORDER_SYMMETRIC_EDGES_HOST_H_
#define MATTERGEN_REORDER_SYMMETRIC_EDGES_HOST_H_

#include <cstdint>

#include "acl/acl.h"

struct aclTensor;
struct aclOpExecutor;

#ifdef __cplusplus
extern "C"
{
#endif
    aclError aclnnMattergenReorderSymmetricEdgesGetWorkspaceSize(
        const aclTensor* edgeIndex, const aclTensor* cellOffsets, const aclTensor* neighbors, const aclTensor* edgeDist,
        const aclTensor* edgeVector, int64_t edgeCapacity, const aclTensor* edgeIndexOut,
        const aclTensor* cellOffsetsOut, const aclTensor* neighborsNew, const aclTensor* edgeDistOut,
        const aclTensor* edgeVectorOut, const aclTensor* numEdgesOut, uint64_t* workspaceSize,
        aclOpExecutor** executor);
    aclError aclnnMattergenReorderSymmetricEdges(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                 aclrtStream stream);
#ifdef __cplusplus
}
#endif

#endif  // MATTERGEN_REORDER_SYMMETRIC_EDGES_HOST_H_
