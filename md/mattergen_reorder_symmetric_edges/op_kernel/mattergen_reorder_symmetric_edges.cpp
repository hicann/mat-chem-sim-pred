/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"

// Resource-only formal entry. Public tiling rejects direct graph execution;
// complete semantics are provided by ordered ACLNN Prep/Write launches.
extern "C" __global__ __aicore__ void mattergen_reorder_symmetric_edges(
    GM_ADDR edgeIndex, GM_ADDR cellOffsets, GM_ADDR neighbors, GM_ADDR edgeDist, GM_ADDR edgeVector,
    GM_ADDR edgeIndexOut, GM_ADDR cellOffsetsOut, GM_ADDR neighborsNew, GM_ADDR edgeDistOut, GM_ADDR edgeVectorOut,
    GM_ADDR numEdgesOut, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)edgeIndex;
    (void)cellOffsets;
    (void)neighbors;
    (void)edgeDist;
    (void)edgeVector;
    (void)edgeIndexOut;
    (void)cellOffsetsOut;
    (void)neighborsNew;
    (void)edgeDistOut;
    (void)edgeVectorOut;
    (void)numEdgesOut;
    (void)workspace;
    (void)tiling;
}
