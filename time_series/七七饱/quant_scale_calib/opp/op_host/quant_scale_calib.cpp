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

#include "quant_scale_calib_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(QuantScaleCalibTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, cols);
TILING_DATA_FIELD_DEF(uint32_t, mode);
TILING_DATA_FIELD_DEF(int32_t, qmin);
TILING_DATA_FIELD_DEF(int32_t, qmax);
TILING_DATA_FIELD_DEF(uint32_t, pctBits);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QuantScaleCalib, QuantScaleCalibTilingData)

namespace
{

bool ReadCalibAttrs(const gert::RuntimeAttrs* attrs, int64_t* mode, int64_t* qmin, int64_t* qmax, float* pct)
{
    if (attrs == nullptr || mode == nullptr || qmin == nullptr || qmax == nullptr || pct == nullptr)
    {
        return false;
    }
    const int64_t* mPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* loPtr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* hiPtr = attrs->GetAttrPointer<int64_t>(2);
    const float* pPtr = attrs->GetAttrPointer<float>(3);
    *mode = (mPtr != nullptr) ? *mPtr : 0;
    *qmin = (loPtr != nullptr) ? *loPtr : -128;
    *qmax = (hiPtr != nullptr) ? *hiPtr : 127;
    *pct = (pPtr != nullptr) ? *pPtr : 99.99F;
    return true;
}

bool ExtractRowsCols(const gert::Shape& xShape, int64_t* outRows, int64_t* outCols)
{
    const size_t dimNum = xShape.GetDimNum();
    if (dimNum < 1U || outRows == nullptr || outCols == nullptr)
    {
        return false;
    }
    const int64_t cols = xShape.GetDim(dimNum - 1U);
    if (cols < 1 || cols > quant_scale_calib::kMaxChannels)
    {
        return false;
    }
    int64_t rows = 1;
    for (size_t i = 0U; i + 1U < dimNum; ++i)
    {
        const int64_t d = xShape.GetDim(i);
        if (d < 1 || d > quant_scale_calib::kMaxElements)
        {
            return false;
        }
        rows *= d;
        if (rows > quant_scale_calib::kMaxElements)
        {
            return false;
        }
    }
    *outRows = rows;
    *outCols = cols;
    return true;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t avail = quant_scale_calib::kDefaultMaxCores;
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

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx, const quant_scale_calib::QuantScaleCalibTilingPlan& plan)
{
    QuantScaleCalibTilingData data;
    data.set_rows(plan.rows);
    data.set_cols(plan.cols);
    data.set_mode(plan.mode);
    data.set_qmin(plan.qmin);
    data.set_qmax(plan.qmax);
    data.set_pctBits(plan.pctBits);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    const gert::Shape* xShape = ctx->GetInputShape(0);
    gert::Shape* sShape = ctx->GetOutputShape(0);
    gert::Shape* zShape = ctx->GetOutputShape(1);
    gert::Shape* qShape = ctx->GetOutputShape(2);
    if (xShape == nullptr || sShape == nullptr || zShape == nullptr || qShape == nullptr || xShape->GetDimNum() < 1U)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t c = xShape->GetDim(xShape->GetDimNum() - 1U);
    sShape->SetDimNum(1);
    sShape->SetDim(0, c);
    zShape->SetDimNum(1);
    zShape->SetDim(0, c);
    *qShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    ctx->SetOutputDataType(2, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t mode = 0;
    int64_t qmin = -128;
    int64_t qmax = 127;
    float pct = 99.99F;
    if (!ExtractRowsCols(ctx->GetInputShape(0)->GetStorageShape(), &rows, &cols) ||
        !ReadCalibAttrs(ctx->GetAttrs(), &mode, &qmin, &qmax, &pct))
    {
        return ge::GRAPH_FAILED;
    }
    quant_scale_calib::QuantScaleCalibTilingPlan plan{};
    if (!quant_scale_calib::PlanQuantScaleCalib(rows, cols, mode, qmin, qmax, pct, ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define QUANT_SCALE_CALIB_OPP
#include "quant_scale_calib_def.h"
