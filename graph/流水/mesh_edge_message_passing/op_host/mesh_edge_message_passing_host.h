/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_EDGE_MESSAGE_PASSING_HOST_H_
#define MESH_EDGE_MESSAGE_PASSING_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnMeshEdgeMessagePassingDirect(
    void* node, void* edgeIndex, void* edgeAttr,
    void* we, void* be, void* wn, void* bn,
    void* nodeOut, void* edgeOut,
    int64_t n, int64_t e, int64_t dn, int64_t de, int64_t act, bool residual, void* stream);

#endif  // MESH_EDGE_MESSAGE_PASSING_HOST_H_
