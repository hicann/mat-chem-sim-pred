/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "fft3d_batch_complex_tiling.h"

namespace ge
{
static ge::graphStatus InferFft3dBatchComplexShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape->GetDimNum() != 5U || xShape->GetDim(4) != 2)
    {
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferFft3dBatchComplexDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, ge::DT_FLOAT);
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(Fft3dBatchComplexTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(uint32_t, ctl);
    TILING_DATA_FIELD_DEF(int32_t, b32);
    TILING_DATA_FIELD_DEF(int32_t, lid);
    TILING_DATA_FIELD_DEF(int64_t, b);
    TILING_DATA_FIELD_DEF(int64_t, nx);
    TILING_DATA_FIELD_DEF(int64_t, ny);
    TILING_DATA_FIELD_DEF(int64_t, nz);
    TILING_DATA_FIELD_DEF(float, sc);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Fft3dBatchComplex, Fft3dBatchComplexTilingData)

static bool ValidateShapesAndAttrs(gert::TilingContext* context, bool& inverse, int64_t& normMode, int64_t& axesMask)
{
    if (context == nullptr || context->GetAttrs() == nullptr ||
        context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return false;
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    const auto& yShape = context->GetOutputShape(0)->GetStorageShape();
    if (xShape.GetDimNum() != 5U || yShape.GetDimNum() != 5U || xShape.GetDim(4) != 2)
    {
        return false;
    }
    for (size_t i = 0; i < 5U; ++i)
    {
        if (xShape.GetDim(i) != yShape.GetDim(i))
        {
            return false;
        }
    }
    const bool* invPtr = context->GetAttrs()->GetAttrPointer<bool>(0);
    const int64_t* normPtr = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const int64_t* maskPtr = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (invPtr == nullptr || normPtr == nullptr || maskPtr == nullptr)
    {
        return false;
    }
    inverse = *invPtr;
    normMode = *normPtr;
    axesMask = *maskPtr;
    return true;
}

static void FillFft3dTilingData(const Fft3dBatchComplexTiling& plan, Fft3dBatchComplexTilingData& data)
{
    data.set_kind(plan.kind);
    data.set_ctl(plan.ctl);
    data.set_b32(plan.b32);
    data.set_lid(plan.lid);
    data.set_b(plan.b);
    data.set_nx(plan.nx);
    data.set_ny(plan.ny);
    data.set_nz(plan.nz);
    data.set_sc(plan.sc);
}

static ge::graphStatus TileFft3dBatchComplex(gert::TilingContext* context)
{
    bool inverse = false;
    int64_t normMode = 0;
    int64_t axesMask = 0;
    if (!ValidateShapesAndAttrs(context, inverse, normMode, axesMask))
    {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();

    uint32_t aivCores = 40U;
    size_t sysWorkspace = 0U;
    if (context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        aivCores = platform.GetCoreNumAiv();
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    Fft3dBatchComplexTiling plan{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = fft3d_host_plan::kTilingKeyMix12;
    if (!fft3d_host_plan::BuildPlan(xShape.GetDim(0), xShape.GetDim(1), xShape.GetDim(2), xShape.GetDim(3),
                                    inverse, normMode, axesMask, static_cast<int64_t>(aivCores),
                                    plan, blockDim, tilingKey))
    {
        return ge::GRAPH_FAILED;
    }

    Fft3dBatchComplexTilingData data;
    FillFft3dTilingData(plan, data);
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = sysWorkspace;
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

#define FFT3D_BATCH_COMPLEX_OPP
#include "fft3d_batch_complex_def.h"
