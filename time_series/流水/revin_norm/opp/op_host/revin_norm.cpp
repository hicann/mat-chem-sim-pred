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
#include "revin_norm_tiling.h"

namespace ge
{
static ge::graphStatus InferRevINNormShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* mShape = context->GetOutputShape(1);
    gert::Shape* sShape = context->GetOutputShape(2);
    if (xShape->GetDimNum() != 3U || yShape == nullptr || mShape == nullptr || sShape == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    mShape->SetDimNum(2U);
    mShape->SetDim(0, xShape->GetDim(0));
    mShape->SetDim(1, xShape->GetDim(2));
    *sShape = *mShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferRevINNormDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(2, ge::DT_FLOAT);
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(RevINNormTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, tag);
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, horizon);
    TILING_DATA_FIELD_DEF(uint32_t, channels);
    TILING_DATA_FIELD_DEF(uint32_t, baseWork);
    TILING_DATA_FIELD_DEF(uint32_t, remWork);
    TILING_DATA_FIELD_DEF(uint32_t, affine);
    TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(RevinNorm, RevINNormTilingData)

static bool ValidateAffineInputs(const gert::TilingContext* context, int64_t channels)
{
    const auto* gSt = context->GetInputShape(1);
    const auto* bSt = context->GetInputShape(2);
    if (gSt == nullptr || bSt == nullptr)
    {
        return false;
    }
    const auto& gShape = gSt->GetStorageShape();
    const auto& bShape = bSt->GetStorageShape();
    const bool gValid = (gShape.GetDimNum() == 1U && gShape.GetDim(0) == channels);
    const bool bValid = (bShape.GetDimNum() == 1U && bShape.GetDim(0) == channels);
    return gValid && bValid;
}

static bool ValidateOutputShapes(const gert::TilingContext* context, const gert::Shape& xShape)
{
    const auto* ySt = context->GetOutputShape(0);
    const auto* mSt = context->GetOutputShape(1);
    const auto* sSt = context->GetOutputShape(2);
    if (ySt == nullptr || mSt == nullptr || sSt == nullptr)
    {
        return false;
    }
    const auto& yShape = ySt->GetStorageShape();
    const auto& mShape = mSt->GetStorageShape();
    const auto& sShape = sSt->GetStorageShape();
    const bool yValid = (yShape.GetDimNum() == 3U && yShape.GetDim(0) == xShape.GetDim(0) &&
                         yShape.GetDim(1) == xShape.GetDim(1) && yShape.GetDim(2) == xShape.GetDim(2));
    const bool mValid = (mShape.GetDimNum() == 2U && mShape.GetDim(0) == xShape.GetDim(0) &&
                         mShape.GetDim(1) == xShape.GetDim(2));
    const bool sValid = (sShape.GetDimNum() == 2U && sShape.GetDim(0) == xShape.GetDim(0) &&
                         sShape.GetDim(1) == xShape.GetDim(2));
    return yValid && mValid && sValid;
}

static void PopulateTilingData(const RevINNormTiling& plan, RevINNormTilingData& data)
{
    data.set_tag(plan.tag);
    data.set_batch(plan.batch);
    data.set_horizon(plan.horizon);
    data.set_channels(plan.channels);
    data.set_baseWork(plan.baseWork);
    data.set_remWork(plan.remWork);
    data.set_affine(plan.affine);
    data.set_eps(plan.eps);
}

static ge::graphStatus TileRevINNorm(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    const float* eps = context->GetAttrs()->GetAttrPointer<float>(0);
    const bool* affine = context->GetAttrs()->GetAttrPointer<bool>(1);
    const bool basicValid = (xShape.GetDimNum() == 3U && eps != nullptr && affine != nullptr);
    if (!basicValid || !ValidateAffineInputs(context, xShape.GetDim(2)) || !ValidateOutputShapes(context, xShape))
    {
        return ge::GRAPH_FAILED;
    }

    const uint32_t vecCores = timeseries_host::GetVectorCoreCount(context);
    RevINNormTiling plan{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = revin_host_plan::kTilingKeyMix;
    if (!revin_host_plan::BuildPlan(xShape.GetDim(0), xShape.GetDim(1), xShape.GetDim(2), *eps, *affine,
                                    static_cast<int64_t>(vecCores), plan, blockDim, tilingKey))
    {
        return ge::GRAPH_FAILED;
    }

    RevINNormTilingData data;
    PopulateTilingData(plan, data);

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    size_t sysWorkspace = 0;
    if (tilingKey == revin_host_plan::kTilingKeyMix && context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    workspace[0] = sysWorkspace;
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    return timeseries_host::StoreTilingData(context, data);
}
}  // namespace optiling

#define REVIN_NORM_OPP
#include "revin_norm_def.h"
