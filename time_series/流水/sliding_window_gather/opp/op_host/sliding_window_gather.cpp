/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../common/op_host_utils.h"
#include "register/tilingdata_base.h"
#include "sliding_window_gather_tiling.h"

namespace
{

struct SwgAttrs
{
    int64_t win = 0;
    int64_t stride = 0;
    int64_t dilation = 0;
};

bool ReadSwgAttrs(const gert::RuntimeAttrs* attrs, SwgAttrs& out)
{
    if (attrs == nullptr)
    {
        return false;
    }
    const int64_t* win = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* stride = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* dilation = attrs->GetAttrPointer<int64_t>(2);
    if (win == nullptr || stride == nullptr || dilation == nullptr)
    {
        return false;
    }
    out.win = *win;
    out.stride = *stride;
    out.dilation = *dilation;
    return true;
}

bool MapInputDtype(ge::DataType dt, uint32_t& dtypeCode)
{
    if (dt == ge::DT_FLOAT)
    {
        dtypeCode = 0U;
        return true;
    }
    if (dt == ge::DT_FLOAT16)
    {
        dtypeCode = 1U;
        return true;
    }
    return false;
}

}  // namespace

namespace ge
{

static ge::graphStatus InferSlidingWindowGatherShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    gert::Shape* idxShape = context->GetOutputShape(1);
    if (xShape->GetDimNum() != 2U || outShape == nullptr || idxShape == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    SwgAttrs attrs{};
    int64_t winTotal = 0;
    if (!ReadSwgAttrs(context->GetAttrs(), attrs) ||
        !swg_tiling::ComputeWindowCount(xShape->GetDim(0), attrs.win, attrs.stride, attrs.dilation, winTotal))
    {
        return ge::GRAPH_FAILED;
    }
    outShape->SetDimNum(3U);
    outShape->SetDim(0, winTotal);
    outShape->SetDim(1, attrs.win);
    outShape->SetDim(2, xShape->GetDim(1));

    idxShape->SetDimNum(2U);
    idxShape->SetDim(0, winTotal);
    idxShape->SetDim(1, attrs.win);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferSlidingWindowGatherDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inputType = context->GetInputDataType(0);
    if (inputType != ge::DT_FLOAT && inputType != ge::DT_FLOAT16)
    {
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, inputType) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(1, ge::DT_INT32);
}

}  // namespace ge

namespace optiling
{

BEGIN_TILING_DATA_DEF(SlidingWindowGatherTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, seqLen);
    TILING_DATA_FIELD_DEF(uint32_t, channels);
    TILING_DATA_FIELD_DEF(uint32_t, winTotal);
    TILING_DATA_FIELD_DEF(uint32_t, windowSize);
    TILING_DATA_FIELD_DEF(uint32_t, stride);
    TILING_DATA_FIELD_DEF(uint32_t, dilation);
    TILING_DATA_FIELD_DEF(uint32_t, dtype);
    TILING_DATA_FIELD_DEF(uint32_t, mode);
    TILING_DATA_FIELD_DEF(uint64_t, meta0);
    TILING_DATA_FIELD_DEF(uint64_t, meta1);
    TILING_DATA_FIELD_DEF(uint64_t, meta2);
    TILING_DATA_FIELD_DEF(uint64_t, meta3);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SlidingWindowGather, SlidingWindowGatherTilingData)

static bool ValidateOutputShapes(const gert::TilingContext* context, const swg_tiling::LaunchPlan& plan, int64_t win,
                                 int64_t channels)
{
    const auto* outStorage = context->GetOutputShape(0);
    const auto* idxStorage = context->GetOutputShape(1);
    if (outStorage == nullptr || idxStorage == nullptr)
    {
        return false;
    }
    const auto& outShape = outStorage->GetStorageShape();
    const auto& idxShape = idxStorage->GetStorageShape();
    const int64_t winTotal = static_cast<int64_t>(plan.tiling.winTotal);
    const bool outOk = (outShape.GetDimNum() == 3U) && (outShape.GetDim(0) == winTotal) &&
                       (outShape.GetDim(1) == win) && (outShape.GetDim(2) == channels);
    const bool idxOk = (idxShape.GetDimNum() == 2U) && (idxShape.GetDim(0) == winTotal) &&
                       (idxShape.GetDim(1) == win);
    return outOk && idxOk;
}

static void PopulateTilingData(const swg_tiling::LaunchPlan& plan, SlidingWindowGatherTilingData& data)
{
    data.set_seqLen(plan.tiling.seqLen);
    data.set_channels(plan.tiling.channels);
    data.set_winTotal(plan.tiling.winTotal);
    data.set_windowSize(plan.tiling.windowSize);
    data.set_stride(plan.tiling.stride);
    data.set_dilation(plan.tiling.dilation);
    data.set_dtype(plan.tiling.dtype);
    data.set_mode(plan.tiling.mode);
    data.set_meta0(plan.tiling.meta0);
    data.set_meta1(plan.tiling.meta1);
    data.set_meta2(plan.tiling.meta2);
    data.set_meta3(plan.tiling.meta3);
}

static ge::graphStatus CommitTilingPlan(gert::TilingContext* context, const swg_tiling::LaunchPlan& plan,
                                        SlidingWindowGatherTilingData& data)
{
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    size_t sysWorkspace = 0;
    if (plan.tilingKey == swg_tiling::kTilingKeyMix && context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    workspace[0] = sysWorkspace;
    context->SetTilingKey(plan.tilingKey);
    context->SetBlockDim(plan.blockDim);
    return timeseries_host::StoreTilingData(context, data);
}

static ge::graphStatus TileSlidingWindowGather(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputDesc(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    SwgAttrs attrs{};
    uint32_t dtypeCode = 0U;
    if (xShape.GetDimNum() != 2U || !ReadSwgAttrs(context->GetAttrs(), attrs) ||
        !MapInputDtype(context->GetInputDesc(0)->GetDataType(), dtypeCode))
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t vecCores = timeseries_host::GetVectorCoreCount(context);
    swg_tiling::LaunchPlan plan;
    if (!swg_tiling::BuildLaunchPlan(xShape.GetDim(0), xShape.GetDim(1), attrs.win, attrs.stride, attrs.dilation,
                                     dtypeCode, static_cast<int64_t>(vecCores), true, plan))
    {
        return ge::GRAPH_FAILED;
    }
    if (!ValidateOutputShapes(context, plan, attrs.win, xShape.GetDim(1)))
    {
        return ge::GRAPH_FAILED;
    }
    SlidingWindowGatherTilingData data;
    PopulateTilingData(plan, data);
    return CommitTilingPlan(context, plan, data);
}

}  // namespace optiling

#define SLIDING_WINDOW_GATHER_OPP
#include "sliding_window_gather_def.h"
