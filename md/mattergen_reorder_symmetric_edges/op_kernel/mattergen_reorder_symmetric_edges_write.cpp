/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../common/mattergen_graph_kernel_impl.h"
#include "mattergen_reorder_symmetric_edges_tiling.h"

extern "C" __global__ __aicore__ void mattergen_reorder_symmetric_edges_write(
    GM_ADDR edgeIndex, GM_ADDR cellOffsets, GM_ADDR edgeDist, GM_ADDR edgeVector, GM_ADDR pos, GM_ADDR image,
    GM_ADDR keptPerImage, GM_ADDR numEdgesOut, GM_ADDR edgeIndexOut, GM_ADDR cellOffsetsOut, GM_ADDR edgeDistOut,
    GM_ADDR edgeVectorOut, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    if (AscendC::GetBlockIdx() != 0U)
    {
        return;
    }
    const __gm__ MattergenReorderWriteKernelTiling* td =
        reinterpret_cast<const __gm__ MattergenReorderWriteKernelTiling*>(tiling);
    mattergen_graph_device::ReorderWrite(
        reinterpret_cast<const __gm__ int64_t*>(edgeIndex), reinterpret_cast<const __gm__ float*>(cellOffsets),
        reinterpret_cast<const __gm__ float*>(edgeDist), reinterpret_cast<const __gm__ float*>(edgeVector),
        reinterpret_cast<const __gm__ int64_t*>(pos), reinterpret_cast<const __gm__ int32_t*>(image),
        reinterpret_cast<const __gm__ int64_t*>(keptPerImage), reinterpret_cast<const __gm__ int64_t*>(numEdgesOut),
        reinterpret_cast<__gm__ int64_t*>(edgeIndexOut), reinterpret_cast<__gm__ float*>(cellOffsetsOut),
        reinterpret_cast<__gm__ float*>(edgeDistOut), reinterpret_cast<__gm__ float*>(edgeVectorOut), td->numEdges,
        td->edgeCapacity);
}
