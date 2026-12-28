/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mattergen_gather_ragged_dense_impl.h"

extern "C" __global__ __aicore__ void mattergen_gather_ragged_dense_gather_copy(GM_ADDR src, GM_ADDR idSrc,
                                                                                GM_ADDR flat, GM_ADDR out,
                                                                                GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    const __gm__ MattergenGrdCopyKernelTiling* data =
        reinterpret_cast<const __gm__ MattergenGrdCopyKernelTiling*>(tiling);
    if (data == nullptr || data->numRows == 0U || data->numEdges == 0U || data->kmax == 0U)
    {
        return;
    }
    AscendC::TPipe pipe;
    mattergen_grd_detail::GatherCopyOp op(&pipe);
    op.Init(src, idSrc, flat, out, data->numRows, data->numEdges, data->kmax, data->numCols, data->rowsPerCore,
            data->blockNum);
    op.Process();
}
