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

#include "fft3d_batch_complex_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(Fft3dBatchComplexTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, nx);
TILING_DATA_FIELD_DEF(uint32_t, ny);
TILING_DATA_FIELD_DEF(uint32_t, nz);
TILING_DATA_FIELD_DEF(uint32_t, inverse);
TILING_DATA_FIELD_DEF(uint32_t, normMode);
TILING_DATA_FIELD_DEF(uint32_t, axesMask);
TILING_DATA_FIELD_DEF(uint32_t, scaleBits);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Fft3dBatchComplex, Fft3dBatchComplexTilingData)

namespace
{

bool ReadFftAttrs(const gert::RuntimeAttrs* attrs, bool* inverse, int64_t* normMode, int64_t* axesMask)
{
    if (attrs == nullptr || inverse == nullptr || normMode == nullptr || axesMask == nullptr)
    {
        return false;
    }
    const bool* invPtr = attrs->GetAttrPointer<bool>(0);
    const int64_t* normPtr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* axesPtr = attrs->GetAttrPointer<int64_t>(2);
    *inverse = (invPtr != nullptr) ? *invPtr : false;
    *normMode = (normPtr != nullptr) ? *normPtr : 0;
    *axesMask = (axesPtr != nullptr) ? *axesPtr : 7;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetOutputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xs = ctx->GetInputShape(0);
    if (xs->GetDimNum() != 5U || xs->GetDim(4) != 2)
    {
        return ge::GRAPH_FAILED;
    }
    *ctx->GetOutputShape(0) = *xs;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WriteTiling(gert::TilingContext* ctx, const fft3d_batch_complex::Fft3dBatchComplexTilingPlan& plan,
                            uint64_t userWsBytes)
{
    Fft3dBatchComplexTilingData data;
    data.set_batch(plan.batch);
    data.set_nx(plan.nx);
    data.set_ny(plan.ny);
    data.set_nz(plan.nz);
    data.set_inverse(plan.inverse);
    data.set_normMode(plan.normMode);
    data.set_axesMask(plan.axesMask);
    data.set_scaleBits(plan.scaleBits);
    data.set_blockDim(plan.blockDim);
    data.set_reserved(plan.reserved);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    size_t* wsSizes = ctx->GetWorkspaceSizes(1);
    if (wsSizes == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    size_t sysBytes = 0U;
    if (ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
        sysBytes = plat.GetLibApiWorkSpaceSize();
    }
    wsSizes[0] = sysBytes + static_cast<size_t>(userWsBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& xs = ctx->GetInputShape(0)->GetStorageShape();
    bool inverse = false;
    int64_t normMode = 0;
    int64_t axesMask = 7;
    if (xs.GetDimNum() != 5U || xs.GetDim(4) != 2 || !ReadFftAttrs(ctx->GetAttrs(), &inverse, &normMode, &axesMask))
    {
        return ge::GRAPH_FAILED;
    }
    fft3d_batch_complex::Fft3dBatchComplexTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!fft3d_batch_complex::PlanFft3dBatchComplex(xs.GetDim(0), xs.GetDim(1), xs.GetDim(2), xs.GetDim(3), inverse,
                                                    normMode, axesMask, &plan, &userWs))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTiling(ctx, plan, userWs);
}

}  // namespace
}  // namespace optiling

#define FFT3D_BATCH_COMPLEX_OPP
#include "fft3d_batch_complex_def.h"
