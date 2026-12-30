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

#include "cg_tensor_product_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(CgTensorProductTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, numPaths);
TILING_DATA_FIELD_DEF(uint32_t, wLoDim);
TILING_DATA_FIELD_DEF(uint32_t, d1);
TILING_DATA_FIELD_DEF(uint32_t, d2);
TILING_DATA_FIELD_DEF(uint32_t, aCols);
TILING_DATA_FIELD_DEF(uint32_t, bCols);
TILING_DATA_FIELD_DEF(uint32_t, outWidth);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CgTensorProduct, CgTensorProductTilingData)

namespace
{

bool ReadCgAttrs(const gert::RuntimeAttrs* attrs, int64_t* l1, int64_t* l2)
{
    if (attrs == nullptr || l1 == nullptr || l2 == nullptr)
    {
        return false;
    }
    const int64_t* p1 = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* p2 = attrs->GetAttrPointer<int64_t>(1);
    *l1 = (p1 != nullptr) ? *p1 : 1;
    *l2 = (p2 != nullptr) ? *p2 : 1;
    return true;
}

bool ValidateBatchShapes(const gert::Shape& aShape, const gert::Shape& bShape, const gert::Shape& outShape,
                         int64_t* outRows, int64_t* aCols, int64_t* bCols, int64_t* outWidth)
{
    const size_t nd = aShape.GetDimNum();
    if (nd < 2U || bShape.GetDimNum() != nd || outShape.GetDimNum() != nd)
    {
        return false;
    }
    int64_t rows = 1;
    for (size_t i = 0U; i + 1U < nd; ++i)
    {
        const int64_t d = aShape.GetDim(i);
        if (d < 1 || d != bShape.GetDim(i) || d != outShape.GetDim(i) || d > cg_tensor_product::kMaxRows)
        {
            return false;
        }
        rows *= d;
        if (rows > cg_tensor_product::kMaxRows)
        {
            return false;
        }
    }
    *outRows = rows;
    *aCols = aShape.GetDim(nd - 1U);
    *bCols = bShape.GetDim(nd - 1U);
    *outWidth = outShape.GetDim(nd - 1U);
    return true;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t avail = cg_tensor_product::kDefaultMaxCores;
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

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx, const cg_tensor_product::CgTensorProductTilingPlan& plan)
{
    CgTensorProductTilingData data;
    data.set_rows(plan.rows);
    data.set_numPaths(plan.numPaths);
    data.set_wLoDim(plan.wLoDim);
    data.set_d1(plan.d1);
    data.set_d2(plan.d2);
    data.set_aCols(plan.aCols);
    data.set_bCols(plan.bCols);
    data.set_outWidth(plan.outWidth);
    data.set_blockDim(plan.blockDim);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    const gert::Shape* aShape = ctx->GetInputShape(0);
    gert::Shape* outShape = ctx->GetOutputShape(0);
    if (aShape == nullptr || outShape == nullptr || aShape->GetDimNum() < 2U)
    {
        return ge::GRAPH_FAILED;
    }
    *outShape = *aShape;
    outShape->SetDim(aShape->GetDimNum() - 1U, -1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx->GetInputDataType(0) != ge::DT_FLOAT || ctx->GetInputDataType(1) != ge::DT_FLOAT ||
        ctx->GetInputDataType(2) != ge::DT_FLOAT || ctx->GetInputDataType(3) != ge::DT_INT32)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr ||
        ctx->GetInputShape(2) == nullptr || ctx->GetInputShape(3) == nullptr || ctx->GetOutputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    int64_t aCols = 0;
    int64_t bCols = 0;
    int64_t outWidth = 0;
    int64_t l1 = 1;
    int64_t l2 = 1;
    if (!ValidateBatchShapes(ctx->GetInputShape(0)->GetStorageShape(), ctx->GetInputShape(1)->GetStorageShape(),
                             ctx->GetOutputShape(0)->GetStorageShape(), &rows, &aCols, &bCols, &outWidth) ||
        !ReadCgAttrs(ctx->GetAttrs(), &l1, &l2))
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& wShape = ctx->GetInputShape(2)->GetStorageShape();
    const gert::Shape& pShape = ctx->GetInputShape(3)->GetStorageShape();
    const int64_t numPaths = (pShape.GetDimNum() >= 1U) ? pShape.GetDim(0) : -1;
    const int64_t wLoDim = (wShape.GetDimNum() == 4U) ? wShape.GetDim(1) : 0;
    if (wShape.GetDimNum() != 4U || wShape.GetDim(0) != numPaths || wShape.GetDim(2) != (2 * l1 + 1) ||
        wShape.GetDim(3) != (2 * l2 + 1))
    {
        return ge::GRAPH_FAILED;
    }
    cg_tensor_product::CgTensorProductTilingPlan plan{};
    if (!cg_tensor_product::PlanCgTensorProduct(rows, numPaths, wLoDim, l1, l2, aCols, bCols, outWidth,
                                                ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define CG_TENSOR_PRODUCT_OPP
#include "cg_tensor_product_def.h"
