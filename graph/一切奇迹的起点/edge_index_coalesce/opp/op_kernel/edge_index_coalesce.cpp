/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define EC_OPP_ENTRY
#include "edge_index_coalesce_kernel.h"

extern "C" __global__ __aicore__ void edge_index_coalesce(
    GM_ADDR src, GM_ADDR dst, GM_ADDR attr,
    GM_ADDR out_src, GM_ADDR out_dst, GM_ADDR out_attr, GM_ADDR inverse,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    ec_coal_dev::EcKernelArgs args{};
    args.src = reinterpret_cast<__gm__ const int32_t*>(src);
    args.dst = reinterpret_cast<__gm__ const int32_t*>(dst);
    args.attr = reinterpret_cast<__gm__ const float*>(attr);
    args.outSrc = reinterpret_cast<__gm__ int32_t*>(out_src);
    args.outDst = reinterpret_cast<__gm__ int32_t*>(out_dst);
    args.outAttr = reinterpret_cast<__gm__ float*>(out_attr);
    args.inverse = reinterpret_cast<__gm__ int32_t*>(inverse);
    args.numEdges = tilingData.numEdges;
    args.numUnique = tilingData.numUnique;
    args.attrDim = tilingData.attrDim;
    args.numNodes = tilingData.numNodes;
    args.hasAttr = tilingData.hasAttr;
    args.routeId = tilingData.routeId;
    args.padN = tilingData.padN;
    args.fixedD = tilingData.fixedD;
    args.largeNodes = tilingData.largeNodes;
    args.blocks = tilingData.blocks;
    ec_coal_dev::EcDispatchAll(args);
}
