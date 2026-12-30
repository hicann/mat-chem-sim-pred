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

#include "radial_basis_batch_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(RadialBasisBatchTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalEdges);
TILING_DATA_FIELD_DEF(uint32_t, nb);
TILING_DATA_FIELD_DEF(uint32_t, pOrder);
TILING_DATA_FIELD_DEF(uint32_t, isHalf);
TILING_DATA_FIELD_DEF(uint32_t, rcBits);
TILING_DATA_FIELD_DEF(uint32_t, rminBits);
TILING_DATA_FIELD_DEF(uint32_t, c0Bits);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RadialBasisBatch, RadialBasisBatchTilingData)

namespace
{

bool ReadRadialAttrs(const gert::RuntimeAttrs* attrs, float* rc, float* rmin, int64_t* nb, int64_t* pOrder)
{
    if (attrs == nullptr || rc == nullptr || rmin == nullptr || nb == nullptr || pOrder == nullptr)
    {
        return false;
    }
    const float* rcP = attrs->GetAttrPointer<float>(0);
    const float* rmP = attrs->GetAttrPointer<float>(1);
    const int64_t* nbP = attrs->GetAttrPointer<int64_t>(2);
    const int64_t* pP = attrs->GetAttrPointer<int64_t>(3);
    *rc = (rcP != nullptr) ? *rcP : 5.0F;
    *rmin = (rmP != nullptr) ? *rmP : 0.5F;
    *nb = (nbP != nullptr) ? *nbP : 8;
    *pOrder = (pP != nullptr) ? *pP : 5;
    return true;
}

bool ValidateEdgeShapes(const gert::Shape& dShape, const gert::Shape& idxShape, int64_t* outEdges)
{
    if (dShape.GetDimNum() != 3U || idxShape.GetDimNum() != 3U || outEdges == nullptr)
    {
        return false;
    }
    int64_t total = 1;
    for (size_t i = 0U; i < 3U; ++i)
    {
        const int64_t dim = dShape.GetDim(i);
        if (dim != idxShape.GetDim(i) || dim < 1 || dim > radial_basis_batch::kMaxEdges)
        {
            return false;
        }
        total *= dim;
        if (total > radial_basis_batch::kMaxEdges)
        {
            return false;
        }
    }
    *outEdges = total;
    return true;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t avail = radial_basis_batch::kDefaultMaxCores;
    if (ctx != nullptr && ctx->GetPlatformInfo() != nullptr)
    {
        auto plat = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
        const uint32_t aiv = plat.GetCoreNumAiv();
        if (aiv > 0U)
        {
            avail = aiv;
        }
    }
    return avail;
}

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx, const radial_basis_batch::RadialBasisTilingPlan& plan)
{
    RadialBasisBatchTilingData data;
    data.set_totalEdges(plan.totalEdges);
    data.set_nb(plan.nb);
    data.set_pOrder(plan.pOrder);
    data.set_isHalf(plan.isHalf);
    data.set_rcBits(plan.rcBits);
    data.set_rminBits(plan.rminBits);
    data.set_c0Bits(plan.c0Bits);
    data.set_blockDim(plan.blockDim);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    const gert::Shape* dShape = ctx->GetInputShape(0);
    gert::Shape* rbfShape = ctx->GetOutputShape(0);
    float rc = 5.0F;
    float rmin = 0.5F;
    int64_t nb = 8;
    int64_t pOrder = 5;
    if (dShape == nullptr || rbfShape == nullptr || dShape->GetDimNum() != 3U ||
        !ReadRadialAttrs(ctx->GetAttrs(), &rc, &rmin, &nb, &pOrder) || nb < 1 || nb > radial_basis_batch::kMaxNb)
    {
        return ge::GRAPH_FAILED;
    }
    rbfShape->SetDimNum(4);
    rbfShape->SetDim(0, dShape->GetDim(0));
    rbfShape->SetDim(1, dShape->GetDim(1));
    rbfShape->SetDim(2, dShape->GetDim(2));
    rbfShape->SetDim(3, nb);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    const ge::DataType dt = ctx->GetInputDataType(0);
    if ((dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16) || ctx->GetInputDataType(1) != ge::DT_INT32)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, dt);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr ||
        ctx->GetInputDesc(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t totalEdges = 0;
    float rc = 5.0F;
    float rmin = 0.5F;
    int64_t nb = 8;
    int64_t pOrder = 5;
    if (!ValidateEdgeShapes(ctx->GetInputShape(0)->GetStorageShape(), ctx->GetInputShape(1)->GetStorageShape(),
                            &totalEdges) ||
        !ReadRadialAttrs(ctx->GetAttrs(), &rc, &rmin, &nb, &pOrder))
    {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dt = ctx->GetInputDesc(0)->GetDataType();
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16)
    {
        return ge::GRAPH_FAILED;
    }
    radial_basis_batch::RadialBasisTilingPlan plan{};
    if (!radial_basis_batch::PlanRadialBasisBatch(totalEdges, rc, rmin, nb, pOrder, dt == ge::DT_FLOAT16,
                                                  ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define RADIAL_BASIS_BATCH_OPP
#include "radial_basis_batch_def.h"
