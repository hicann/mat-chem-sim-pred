/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_tiling.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SlidingWindowGatherTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, c);
    TILING_DATA_FIELD_DEF(uint32_t, p);
    TILING_DATA_FIELD_DEF(uint32_t, win);
    TILING_DATA_FIELD_DEF(uint32_t, stride);
    TILING_DATA_FIELD_DEF(uint32_t, dilation);
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SlidingWindowGather, SlidingWindowGatherTilingData)

static ge::graphStatus TilingSlidingWindowGather(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    if (xShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* winPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto* stridePtr = attrs->GetAttrPointer<int64_t>(1);
    const auto* dilPtr = attrs->GetAttrPointer<int64_t>(2);
    const int64_t win = (winPtr != nullptr) ? *winPtr : swg_tiling::kDefaultWin;
    const int64_t stride = (stridePtr != nullptr) ? *stridePtr : swg_tiling::kDefaultStride;
    const int64_t dilation = (dilPtr != nullptr) ? *dilPtr : swg_tiling::kDefaultDilation;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());

    swg_tiling::Params params;
    if (!swg_tiling::ValidateAndCompute(
            xShape.GetDim(0), xShape.GetDim(1), win, stride, dilation, coreNum, params)) {
        return ge::GRAPH_FAILED;
    }

    SlidingWindowGatherTilingData tiling;
    tiling.set_c(static_cast<uint32_t>(params.c));
    tiling.set_p(static_cast<uint32_t>(params.p));
    tiling.set_win(static_cast<uint32_t>(params.win));
    tiling.set_stride(static_cast<uint32_t>(params.stride));
    tiling.set_dilation(static_cast<uint32_t>(params.dilation));
    tiling.set_blockNum(params.blockDim);

    auto* workspaces = context->GetWorkspaceSizes(1);
    auto* rawTiling = context->GetRawTilingData();
    if (workspaces == nullptr || rawTiling == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    context->SetBlockDim(params.blockDim);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferSlidingWindowGatherShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return GRAPH_FAILED;
    }
    const auto* xShape = context->GetInputShape(0);
    if (xShape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* winPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto* stridePtr = attrs->GetAttrPointer<int64_t>(1);
    const auto* dilPtr = attrs->GetAttrPointer<int64_t>(2);
    const int64_t win = (winPtr != nullptr) ? *winPtr : swg_tiling::kDefaultWin;
    const int64_t stride = (stridePtr != nullptr) ? *stridePtr : swg_tiling::kDefaultStride;
    const int64_t dilation = (dilPtr != nullptr) ? *dilPtr : swg_tiling::kDefaultDilation;
    swg_tiling::Params params;
    if (!swg_tiling::ValidateAndCompute(
            xShape->GetDim(0), xShape->GetDim(1), win, stride, dilation, 1, params)) {
        return GRAPH_FAILED;
    }
    auto* outShape = context->GetOutputShape(0);
    auto* idxShape = context->GetOutputShape(1);
    if (outShape == nullptr || idxShape == nullptr) {
        return GRAPH_FAILED;
    }
    outShape->SetDimNum(3);
    outShape->SetDim(0, params.p);
    outShape->SetDim(1, params.win);
    outShape->SetDim(2, params.c);
    idxShape->SetDimNum(2);
    idxShape->SetDim(0, params.p);
    idxShape->SetDim(1, params.win);
    return GRAPH_SUCCESS;
}

static graphStatus InferSlidingWindowGatherDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, context->GetInputDataType(0)) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(1, DT_INT32) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

}  // namespace ge

#define SWG_OPP_BUILD
#include "sliding_window_gather_def.h"
