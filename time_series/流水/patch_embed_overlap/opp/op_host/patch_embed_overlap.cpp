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
#include "patch_embed_overlap_tiling.h"

namespace ge
{
static ge::graphStatus InferPatchEmbedOverlapShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    gert::Shape* mShape = context->GetOutputShape(1);
    if (xShape->GetDimNum() != 3U || zShape == nullptr || mShape == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t* patchLen = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t* stride = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (patchLen == nullptr || stride == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t numP = 0;
    if (!peo_host_plan::ComputePatchCount(xShape->GetDim(2), *patchLen, *stride, numP))
    {
        return ge::GRAPH_FAILED;
    }
    zShape->SetDimNum(4U);
    zShape->SetDim(0, xShape->GetDim(0));
    zShape->SetDim(1, xShape->GetDim(1));
    zShape->SetDim(2, numP);
    zShape->SetDim(3, *patchLen);

    mShape->SetDimNum(3U);
    mShape->SetDim(0, xShape->GetDim(0));
    mShape->SetDim(1, xShape->GetDim(1));
    mShape->SetDim(2, numP);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferPatchEmbedOverlapDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(1, ge::DT_UINT8);
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(PatchEmbedOverlapTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(int32_t, i0);
    TILING_DATA_FIELD_DEF(int32_t, i1);
    TILING_DATA_FIELD_DEF(int32_t, i2);
    TILING_DATA_FIELD_DEF(int32_t, i3);
    TILING_DATA_FIELD_DEF(int64_t, d0);
    TILING_DATA_FIELD_DEF(uint64_t, u0);
    TILING_DATA_FIELD_DEF(uint64_t, u1);
    TILING_DATA_FIELD_DEF(uint64_t, u2);
    TILING_DATA_FIELD_DEF(uint64_t, u3);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PatchEmbedOverlap, PatchEmbedOverlapTilingData)

static bool ValidateOutputShapes(const gert::TilingContext* context, const gert::Shape& xShape,
                                 int64_t numP, int64_t patchLen)
{
    const auto* zSt = context->GetOutputShape(0);
    const auto* mSt = context->GetOutputShape(1);
    if (zSt == nullptr || mSt == nullptr)
    {
        return false;
    }
    const auto& zShape = zSt->GetStorageShape();
    const auto& mShape = mSt->GetStorageShape();
    const bool zRankOk = (zShape.GetDimNum() == 4U) && (zShape.GetDim(0) == xShape.GetDim(0)) &&
                         (zShape.GetDim(1) == xShape.GetDim(1));
    const bool zTailOk = zRankOk && (zShape.GetDim(2) == numP) && (zShape.GetDim(3) == patchLen);
    if (!zTailOk)
    {
        return false;
    }
    const bool mOk = (mShape.GetDimNum() == 3U) && (mShape.GetDim(0) == xShape.GetDim(0)) &&
                     (mShape.GetDim(1) == xShape.GetDim(1)) && (mShape.GetDim(2) == numP);
    return mOk;
}

static bool ExtractTilingInputs(const gert::TilingContext* context, const gert::Shape*& xShape,
                                int64_t& patchLen, int64_t& stride, int64_t& padMode)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputShape(0) == nullptr)
    {
        return false;
    }
    xShape = &context->GetInputShape(0)->GetStorageShape();
    if (xShape->GetDimNum() != 3U)
    {
        return false;
    }
    const int64_t* patchLenPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t* stridePtr = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const int64_t* padModePtr = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (patchLenPtr == nullptr || stridePtr == nullptr || padModePtr == nullptr)
    {
        return false;
    }
    patchLen = *patchLenPtr;
    stride = *stridePtr;
    padMode = *padModePtr;
    int64_t numP = 0;
    if (!peo_host_plan::ComputePatchCount(xShape->GetDim(2), patchLen, stride, numP))
    {
        return false;
    }
    return ValidateOutputShapes(context, *xShape, numP, patchLen);
}

static void FillTilingData(const PatchEmbedOverlapTiling& plan, PatchEmbedOverlapTilingData& data)
{
    data.set_kind(plan.kind);
    data.set_i0(plan.i0);
    data.set_i1(plan.i1);
    data.set_i2(plan.i2);
    data.set_i3(plan.i3);
    data.set_d0(plan.d0);
    data.set_u0(plan.u0);
    data.set_u1(plan.u1);
    data.set_u2(plan.u2);
    data.set_u3(plan.u3);
}

static ge::graphStatus TilePatchEmbedOverlap(gert::TilingContext* context)
{
    const gert::Shape* xShape = nullptr;
    int64_t patchLen = 0;
    int64_t stride = 0;
    int64_t padMode = 0;
    if (!ExtractTilingInputs(context, xShape, patchLen, stride, padMode))
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t vecCores = timeseries_host::GetVectorCoreCount(context);
    PatchEmbedOverlapTiling plan{};
    uint32_t blockDim = 1U;
    if (!peo_host_plan::BuildPlan(xShape->GetDim(0), xShape->GetDim(1), xShape->GetDim(2), patchLen, stride, padMode,
                                  static_cast<int64_t>(vecCores), plan, blockDim))
    {
        return ge::GRAPH_FAILED;
    }
    PatchEmbedOverlapTilingData data;
    FillTilingData(plan, data);
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    size_t sysWorkspace = 0;
    if (context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    workspace[0] = sysWorkspace;
    context->SetBlockDim(blockDim);
    return timeseries_host::StoreTilingData(context, data);
}
}  // namespace optiling

#define PATCH_EMBED_OVERLAP_OPP
#include "patch_embed_overlap_def.h"
