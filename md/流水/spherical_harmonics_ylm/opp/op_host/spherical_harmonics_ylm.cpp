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
#include "spherical_harmonics_ylm_tiling.h"

namespace ge
{
static ge::graphStatus InferSphericalHarmonicsYlmShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* dShape = context->GetInputShape(0);
    gert::Shape* oShape = context->GetOutputShape(0);
    const int64_t* lmax = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (dShape->GetDimNum() != 4U || dShape->GetDim(3) != 3 || lmax == nullptr || *lmax < 0 || *lmax > 4)
    {
        return ge::GRAPH_FAILED;
    }
    oShape->SetDimNum(4U);
    oShape->SetDim(0, dShape->GetDim(0));
    oShape->SetDim(1, dShape->GetDim(1));
    oShape->SetDim(2, dShape->GetDim(2));
    oShape->SetDim(3, (*lmax + 1) * (*lmax + 1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferSphericalHarmonicsYlmDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inType = context->GetInputDataType(0);
    return (inType == ge::DT_FLOAT) ? context->SetOutputDataType(0, inType) : ge::GRAPH_FAILED;
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(SphericalHarmonicsYlmTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(int32_t, lmax);
    TILING_DATA_FIELD_DEF(int64_t, total);
    TILING_DATA_FIELD_DEF(uint64_t, tc);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SphericalHarmonicsYlm, SphericalHarmonicsYlmTilingData)

static bool ValidateTilingShapes(const gert::Shape& dShape, const gert::Shape& oShape,
                                 int64_t lmax, int64_t& total)
{
    const bool badRank = (dShape.GetDimNum() != 4U || dShape.GetDim(3) != 3 || oShape.GetDimNum() != 4U);
    if (badRank || lmax < 0 || lmax > 4)
    {
        return false;
    }
    const int64_t comp = (lmax + 1) * (lmax + 1);
    const bool dimMismatch = (oShape.GetDim(0) != dShape.GetDim(0) || oShape.GetDim(1) != dShape.GetDim(1) ||
                              oShape.GetDim(2) != dShape.GetDim(2) || oShape.GetDim(3) != comp);
    if (dimMismatch)
    {
        return false;
    }
    if (dShape.GetDim(0) <= 0 || dShape.GetDim(1) <= 0 || dShape.GetDim(2) <= 0)
    {
        return false;
    }
    total = dShape.GetDim(0) * dShape.GetDim(1) * dShape.GetDim(2);
    return true;
}

static bool ExtractTilingInputs(const gert::TilingContext* context, int64_t& total, int64_t& lmax)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetOutputShape(0) == nullptr)
    {
        return false;
    }
    const int64_t* lmaxPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (lmaxPtr == nullptr)
    {
        return false;
    }
    lmax = *lmaxPtr;
    const auto& dShape = context->GetInputShape(0)->GetStorageShape();
    const auto& oShape = context->GetOutputShape(0)->GetStorageShape();
    return ValidateTilingShapes(dShape, oShape, lmax, total);
}

static ge::graphStatus TileSphericalHarmonicsYlm(gert::TilingContext* context)
{
    int64_t total = 0;
    int64_t lmax = 0;
    if (!ExtractTilingInputs(context, total, lmax))
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t aivNum = 40U;
    size_t libWsBytes = 0U;
    if (context->GetPlatformInfo() != nullptr) {
        platform_ascendc::PlatformAscendC plat(context->GetPlatformInfo());
        aivNum = plat.GetCoreNumAiv();
        libWsBytes = plat.GetLibApiWorkSpaceSize();
    }
    SphericalHarmonicsYlmTiling plan{};
    uint32_t blockDim = 1U;
    if (!ylm_host_plan::BuildPlan(total, lmax, static_cast<int64_t>(aivNum), plan, blockDim)) {
        return ge::GRAPH_FAILED;
    }

    SphericalHarmonicsYlmTilingData tilingBuf;
    tilingBuf.set_kind(plan.kind);
    tilingBuf.set_lmax(plan.lmax);
    tilingBuf.set_total(plan.total);
    tilingBuf.set_tc(plan.tc);

    size_t* wsArr = context->GetWorkspaceSizes(1);
    auto* rawBuf = context->GetRawTilingData();
    const size_t needBytes = tilingBuf.GetDataSize();
    if (wsArr == nullptr || rawBuf == nullptr || rawBuf->GetCapacity() < needBytes) {
        return ge::GRAPH_FAILED;
    }
    wsArr[0] = libWsBytes;
    context->SetBlockDim(blockDim);
    tilingBuf.SaveToBuffer(rawBuf->GetData(), rawBuf->GetCapacity());
    rawBuf->SetDataSize(needBytes);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

#define SPHERICAL_HARMONICS_YLM_OPP
#include "spherical_harmonics_ylm_def.h"
