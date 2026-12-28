/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EDGE_INDEX_COALESCE_HOST_H
#define EDGE_INDEX_COALESCE_HOST_H

#include <cstdint>

extern "C" uint64_t aclnnEdgeIndexCoalesceGetWorkspaceSize(
    int64_t numEdges, int64_t numUnique, int64_t attrDim);

extern "C" int32_t aclnnEdgeIndexCoalesce(
    void* src, void* dst, void* attr,
    void* outSrc, void* outDst, void* outAttr, void* inverse,
    int64_t numEdges, int64_t numUnique, int64_t attrDim, int64_t numNodes,
    void* workspace, uint64_t workspaceSize, void* stream);

#endif
