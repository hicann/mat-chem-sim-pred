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
#include "radial_basis_batch_tiling.h"

namespace ge
{
static ge::graphStatus InferRadialBasisBatchShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* dShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    const int64_t* nB = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (dShape->GetDimNum() != 3U || nB == nullptr || *nB <= 0)
    {
        return ge::GRAPH_FAILED;
    }
    outShape->SetDimNum(4U);
    outShape->SetDim(0, dShape->GetDim(0));
    outShape->SetDim(1, dShape->GetDim(1));
    outShape->SetDim(2, dShape->GetDim(2));
    outShape->SetDim(3, *nB);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferRadialBasisBatchDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dt = context->GetInputDataType(0);
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16)
    {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, dt);
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(RadialBasisBatchTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(uint32_t, nb);
    TILING_DATA_FIELD_DEF(uint32_t, order);
    TILING_DATA_FIELD_DEF(uint32_t, isFp16);
    TILING_DATA_FIELD_DEF(uint64_t, totalN);
    TILING_DATA_FIELD_DEF(uint64_t, descOrSlice);
    TILING_DATA_FIELD_DEF(float, rLo);
    TILING_DATA_FIELD_DEF(float, rHi);
    TILING_DATA_FIELD_DEF(float, yMul);
    TILING_DATA_FIELD_DEF(float, qMul);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(RadialBasisBatch, RadialBasisBatchTilingData)

struct ParsedTilingInputs
{
    uint64_t nEdges;
    float rC;
    float rMin;
    int64_t nB;
    int64_t orderP;
    uint32_t isFp16;
};

static bool HasValidContextPtrs(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputDesc(0) == nullptr)
    {
        return false;
    }
    const bool shapesOk = context->GetInputShape(0) != nullptr && context->GetInputShape(1) != nullptr &&
                          context->GetOutputShape(0) != nullptr;
    return shapesOk;
}

static bool ValidateTilingShapes(gert::TilingContext* context, uint64_t& nEdges, int64_t& outLastDim)
{
    const auto& dShape = context->GetInputShape(0)->GetStorageShape();
    const auto& iShape = context->GetInputShape(1)->GetStorageShape();
    const auto& oShape = context->GetOutputShape(0)->GetStorageShape();
    if (dShape.GetDimNum() != 3U || iShape.GetDimNum() != 3U || oShape.GetDimNum() != 4U)
    {
        return false;
    }
    for (size_t i = 0; i < 3U; ++i)
    {
        if (dShape.GetDim(i) <= 0 || iShape.GetDim(i) != dShape.GetDim(i) || oShape.GetDim(i) != dShape.GetDim(i))
        {
            return false;
        }
    }
    nEdges = static_cast<uint64_t>(dShape.GetDim(0)) * static_cast<uint64_t>(dShape.GetDim(1)) *
             static_cast<uint64_t>(dShape.GetDim(2));
    outLastDim = oShape.GetDim(3);
    return true;
}

static bool ParseTilingInputs(gert::TilingContext* context, ParsedTilingInputs& in)
{
    if (!HasValidContextPtrs(context))
    {
        return false;
    }
    int64_t outLastDim = 0;
    if (!ValidateTilingShapes(context, in.nEdges, outLastDim))
    {
        return false;
    }
    const float* rC = context->GetAttrs()->GetAttrPointer<float>(0);
    const float* rMin = context->GetAttrs()->GetAttrPointer<float>(1);
    const int64_t* nB = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t* orderP = context->GetAttrs()->GetAttrPointer<int64_t>(3);
    const bool attrsOk = (rC != nullptr && rMin != nullptr && nB != nullptr && orderP != nullptr);
    if (!attrsOk || outLastDim != *nB)
    {
        return false;
    }
    const ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16)
    {
        return false;
    }
    in.rC = *rC;
    in.rMin = *rMin;
    in.nB = *nB;
    in.orderP = *orderP;
    in.isFp16 = (dt == ge::DT_FLOAT16) ? 1U : 0U;
    return true;
}

static ge::graphStatus SaveTilingResult(gert::TilingContext* context, const RadialBasisBatchTiling& plan,
                                        uint32_t blockDim, size_t sysWorkspace)
{
    RadialBasisBatchTilingData data;
    data.set_kind(plan.kind);
    data.set_nb(plan.nb);
    data.set_order(plan.order);
    data.set_isFp16(plan.isFp16);
    data.set_totalN(plan.totalN);
    data.set_descOrSlice(plan.descOrSlice);
    data.set_rLo(plan.rLo);
    data.set_rHi(plan.rHi);
    data.set_yMul(plan.yMul);
    data.set_qMul(plan.qMul);

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = sysWorkspace;
    context->SetBlockDim(blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TileRadialBasisBatch(gert::TilingContext* context)
{
    ParsedTilingInputs in{};
    if (!ParseTilingInputs(context, in))
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t aivCores = 40U;
    size_t sysWorkspace = 0;
    if (context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        aivCores = platform.GetCoreNumAiv();
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    RadialBasisBatchTiling plan{};
    uint32_t blockDim = 1U;
    if (!rbf_host_plan::BuildPlan(in.nEdges, in.rC, in.rMin, in.nB, in.orderP, in.isFp16,
                                  static_cast<int64_t>(aivCores), plan, blockDim))
    {
        return ge::GRAPH_FAILED;
    }
    return SaveTilingResult(context, plan, blockDim, sysWorkspace);
}
}  // namespace optiling

#define RADIAL_BASIS_BATCH_OPP
#include "radial_basis_batch_def.h"
