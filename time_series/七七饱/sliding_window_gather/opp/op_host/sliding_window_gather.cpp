/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <initializer_list>

#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/tilingdata_base.h"
#include "sliding_window_gather_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(SlidingWindowGatherTilingData)
TILING_DATA_FIELD_DEF(uint32_t, length);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, windows);
TILING_DATA_FIELD_DEF(uint32_t, win);
TILING_DATA_FIELD_DEF(uint32_t, stride);
TILING_DATA_FIELD_DEF(uint32_t, dilation);
TILING_DATA_FIELD_DEF(uint32_t, tileRows);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, param0);
TILING_DATA_FIELD_DEF(uint32_t, param1);
TILING_DATA_FIELD_DEF(uint32_t, param2);
TILING_DATA_FIELD_DEF(uint32_t, param3);
TILING_DATA_FIELD_DEF(uint32_t, param4);
TILING_DATA_FIELD_DEF(uint32_t, param5);
TILING_DATA_FIELD_DEF(uint32_t, param6);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SlidingWindowGather, SlidingWindowGatherTilingData)

namespace
{

bool SetShape(gert::Shape* shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr)
    {
        return false;
    }
    shape->SetDimNum(dims.size());
    size_t axis = 0U;
    for (int64_t dim : dims)
    {
        shape->SetDim(axis++, dim);
    }
    return true;
}

bool MatchesShape(const gert::StorageShape* shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != dims.size())
    {
        return false;
    }
    size_t axis = 0U;
    for (int64_t dim : dims)
    {
        if (shape->GetStorageShape().GetDim(axis++) != dim)
        {
            return false;
        }
    }
    return true;
}

bool ReadAttrs(const gert::RuntimeAttrs* attrs, int64_t* win, int64_t* stride, int64_t* dilation)
{
    if (attrs == nullptr || win == nullptr || stride == nullptr || dilation == nullptr)
    {
        return false;
    }
    const auto* w = attrs->GetInt(0);
    const auto* s = attrs->GetInt(1);
    const auto* d = attrs->GetInt(2);
    if (w == nullptr || s == nullptr || d == nullptr)
    {
        return false;
    }
    *win = *w;
    *stride = *s;
    *dilation = *d;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto* xShape = ctx->GetInputShape(0);
    int64_t win = 0;
    int64_t stride = 0;
    int64_t dilation = 0;
    if (xShape == nullptr || xShape->GetDimNum() != 2U || !ReadAttrs(ctx->GetAttrs(), &win, &stride, &dilation))
    {
        return ge::GRAPH_FAILED;
    }
    int64_t windows = 0;
    if (!sliding_window_gather::ComputeWindowCount(xShape->GetDim(0), xShape->GetDim(1), win, stride, dilation,
                                                   &windows))
    {
        return ge::GRAPH_FAILED;
    }
    return (SetShape(ctx->GetOutputShape(0), {windows, win, xShape->GetDim(1)}) &&
            SetShape(ctx->GetOutputShape(1), {windows, win}))
               ? ge::GRAPH_SUCCESS
               : ge::GRAPH_FAILED;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t coreNum = sliding_window_gather::kDefaultMaxCores;
    if (ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aivNum > 0U)
        {
            coreNum = aivNum;
        }
    }
    return coreNum;
}

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx, const sliding_window_gather::SlidingWindowTilingPlan& plan)
{
    SlidingWindowGatherTilingData data;
    data.set_length(plan.length);
    data.set_channels(plan.channels);
    data.set_windows(plan.windows);
    data.set_win(plan.win);
    data.set_stride(plan.stride);
    data.set_dilation(plan.dilation);
    data.set_tileRows(plan.tileRows);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    data.set_param0(plan.param0);
    data.set_param1(plan.param1);
    data.set_param2(plan.param2);
    data.set_param3(plan.param3);
    data.set_param4(plan.param4);
    data.set_param5(plan.param5);
    data.set_param6(plan.param6);

    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    ctx->SetBlockDim(plan.blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto* xTensorShape = ctx->GetInputShape(0);
    int64_t win = 0;
    int64_t stride = 0;
    int64_t dilation = 0;
    if (xTensorShape == nullptr || !ReadAttrs(ctx->GetAttrs(), &win, &stride, &dilation))
    {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = xTensorShape->GetStorageShape();
    if (xShape.GetDimNum() != 2U)
    {
        return ge::GRAPH_FAILED;
    }
    sliding_window_gather::SlidingWindowTilingPlan plan{};
    if (!sliding_window_gather::PlanSlidingWindowGather(xShape.GetDim(0), xShape.GetDim(1), win, stride, dilation,
                                                        ResolveCoreNum(ctx), true, &plan))
    {
        return ge::GRAPH_FAILED;
    }
    if (!MatchesShape(ctx->GetOutputShape(0), {static_cast<int64_t>(plan.windows), win, xShape.GetDim(1)}) ||
        !MatchesShape(ctx->GetOutputShape(1), {static_cast<int64_t>(plan.windows), win}))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define SLIDING_WINDOW_GATHER_OPP
#include "sliding_window_gather_def.h"
