/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mattergen_ragged_dense_scatter_copy_impl.h"
#include "mattergen_ragged_dense_scatter_copy_tiling.h"

extern "C" __global__ __aicore__ void mattergen_ragged_dense_scatter_copy(GM_ADDR src, GM_ADDR flat, GM_ADDR out,
                                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    const __gm__ MattergenRaggedDenseScatterCopyKernelTiling* tilingData =
        reinterpret_cast<const __gm__ MattergenRaggedDenseScatterCopyKernelTiling*>(tiling);
    mattergen_rds_detail::RunCopy(tilingData->dtype, src, nullptr, nullptr, flat, out, tilingData->numRows,
                                  tilingData->outputRows, 0U, tilingData->numCols, tilingData->rowsPerCore, true);
}
