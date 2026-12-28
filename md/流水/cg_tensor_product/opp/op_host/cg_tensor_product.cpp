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
#include "cg_tensor_product_tiling.h"

namespace ge
{
static ge::graphStatus InferCgTensorProductShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* aShape = context->GetInputShape(0);
    gert::Shape* oShape = context->GetOutputShape(0);
    const int64_t* outWidth = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (aShape->GetDimNum() != 2U || outWidth == nullptr || *outWidth <= 0)
    {
        return ge::GRAPH_FAILED;
    }
    oShape->SetDimNum(2U);
    oShape->SetDim(0, aShape->GetDim(0));
    oShape->SetDim(1, *outWidth);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferCgTensorProductDataType(gert::InferDataTypeContext* context)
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
BEGIN_TILING_DATA_DEF(CgTensorProductTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, tier);
    TILING_DATA_FIELD_DEF(int32_t, bnWidth);
    TILING_DATA_FIELD_DEF(int64_t, bn);
    TILING_DATA_FIELD_DEF(uint64_t, shapeTiny);
    TILING_DATA_FIELD_DEF(uint64_t, metaWide);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CgTensorProduct, CgTensorProductTilingData)

struct TilingInputDims
{
    int64_t bn;
    int64_t w1;
    int64_t w2;
    int64_t p;
    int64_t lo;
    int64_t l1;
    int64_t l2;
    int64_t outWidth;
};

static bool HasValidTilingContext(const gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return false;
    }
    const bool in01Ok = (context->GetInputShape(0) != nullptr && context->GetInputShape(1) != nullptr);
    const bool in23Ok = (context->GetInputShape(2) != nullptr && context->GetInputShape(3) != nullptr);
    return in01Ok && in23Ok;
}

static bool ExtractTilingDims(const gert::TilingContext* context, TilingInputDims& dims)
{
    const auto& aShape = context->GetInputShape(0)->GetStorageShape();
    const auto& bShape = context->GetInputShape(1)->GetStorageShape();
    const auto& wShape = context->GetInputShape(2)->GetStorageShape();
    const auto& pShape = context->GetInputShape(3)->GetStorageShape();
    const auto& oShape = context->GetOutputShape(0)->GetStorageShape();
    const bool ranksOk = (aShape.GetDimNum() == 2U && bShape.GetDimNum() == 2U && wShape.GetDimNum() == 4U);
    const bool tailRanksOk = (pShape.GetDimNum() == 2U && oShape.GetDimNum() == 2U);
    if (!ranksOk || !tailRanksOk)
    {
        return false;
    }
    const int64_t* l1 = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t* l2 = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const int64_t* outWidth = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (l1 == nullptr || l2 == nullptr || outWidth == nullptr)
    {
        return false;
    }
    dims.bn = aShape.GetDim(0);
    dims.w1 = aShape.GetDim(1);
    dims.w2 = bShape.GetDim(1);
    dims.p = pShape.GetDim(0);
    dims.lo = wShape.GetDim(1);
    dims.l1 = *l1;
    dims.l2 = *l2;
    dims.outWidth = *outWidth;
    const bool wMatch = (wShape.GetDim(0) == dims.p && wShape.GetDim(2) == dims.w1 && wShape.GetDim(3) == dims.w2);
    const bool ioMatch = (bShape.GetDim(0) == dims.bn && pShape.GetDim(1) == 4 &&
                          oShape.GetDim(0) == dims.bn && oShape.GetDim(1) == dims.outWidth);
    return wMatch && ioMatch;
}

static ge::graphStatus CommitTilingOutput(gert::TilingContext* context, const CgTensorProductTiling& plan,
                                          uint32_t blockDim, size_t totalWs)
{
    CgTensorProductTilingData data;
    data.set_tier(plan.tier);
    data.set_bnWidth(plan.bnWidth);
    data.set_bn(plan.bn);
    data.set_shapeTiny(plan.shapeTiny);
    data.set_metaWide(plan.metaWide);

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = totalWs;
    context->SetBlockDim(blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TileCgTensorProduct(gert::TilingContext* context)
{
    if (!HasValidTilingContext(context))
    {
        return ge::GRAPH_FAILED;
    }
    TilingInputDims dims{};
    if (!ExtractTilingDims(context, dims))
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t aicCores = 20U;
    size_t sysWorkspace = 0U;
    if (context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        aicCores = platform.GetCoreNumAic();
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    CgTensorProductTiling plan{};
    uint32_t blockDim = 1U;
    size_t userWs = 0U;
    if (!cgtp_host_plan::BuildPlan(dims.bn, dims.w1, dims.w2, dims.p, dims.lo, dims.outWidth,
                                   dims.l1, dims.l2, static_cast<int64_t>(aicCores), plan, blockDim, userWs))
    {
        return ge::GRAPH_FAILED;
    }
    return CommitTilingOutput(context, plan, blockDim, sysWorkspace + userWs);
}
}  // namespace optiling

#define CG_TENSOR_PRODUCT_OPP
#include "cg_tensor_product_def.h"
