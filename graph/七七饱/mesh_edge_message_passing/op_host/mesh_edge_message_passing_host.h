/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRAPH_MESH_EDGE_MESSAGE_PASSING_OP_HOST_MESH_EDGE_MESSAGE_PASSING_HOST_H
#define GRAPH_MESH_EDGE_MESSAGE_PASSING_OP_HOST_MESH_EDGE_MESSAGE_PASSING_HOST_H

#include <cstdint>

extern "C" uint64_t aclnnMeshEdgeMessagePassingGetWorkspaceSize(int64_t numNodes, int64_t numEdges, int64_t dimNode,
                                                                int64_t dimEdge, int64_t act, bool residual);

extern "C" int32_t aclnnMeshEdgeMessagePassing(void* node, void* edge_index, void* edge_attr, void* we, void* be,
                                               void* wn, void* bn, void* node_out, void* edge_out, int64_t numNodes,
                                               int64_t numEdges, int64_t dimNode, int64_t dimEdge, int64_t act,
                                               bool residual, void* workspace, uint64_t workspaceSize, void* stream);

#endif
