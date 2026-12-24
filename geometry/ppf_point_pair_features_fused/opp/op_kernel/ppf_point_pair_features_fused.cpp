/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define GEOMETRY_OPP
#include "ppf_point_pair_features_fused_kernel.h"

extern "C" __global__ __aicore__ void ppf_point_pair_features_fused(
    GM_ADDR position, GM_ADDR normal, GM_ADDR source_index, GM_ADDR target_index,
    GM_ADDR features, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    PpfPointPairFeaturesFusedKernel op;
    op.Init(position, normal, source_index, target_index, features, data.nodes, data.edges);
    op.Process();
}
