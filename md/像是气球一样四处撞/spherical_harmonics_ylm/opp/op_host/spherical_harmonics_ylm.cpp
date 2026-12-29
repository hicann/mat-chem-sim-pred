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

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "spherical_harmonics_ylm_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(SphericalHarmonicsYlmTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalDirs);
TILING_DATA_FIELD_DEF(uint32_t, lmax);
TILING_DATA_FIELD_DEF(uint32_t, outDim);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SphericalHarmonicsYlm, SphericalHarmonicsYlmTilingData)

namespace
{

bool ReadLmax(const gert::RuntimeAttrs* attrs, int64_t* lmax)
{
    if (attrs == nullptr || lmax == nullptr)
    {
        return false;
    }
    const int64_t* p = attrs->GetAttrPointer<int64_t>(0);
    *lmax = (p != nullptr) ? *p : 3;
    return true;
}

bool ValidateDirShape(const gert::Shape& shape, int64_t* totalDirs)
{
    if (shape.GetDimNum() != 4U || shape.GetDim(3) != 3 || totalDirs == nullptr)
    {
        return false;
    }
    int64_t total = 1;
    for (size_t i = 0U; i < 3U; ++i)
    {
        const int64_t d = shape.GetDim(i);
        if (d < 1 || d > spherical_harmonics_ylm::kMaxDirs)
        {
            return false;
        }
        total *= d;
        if (total > spherical_harmonics_ylm::kMaxDirs)
        {
            return false;
        }
    }
    *totalDirs = total;
    return true;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t avail = spherical_harmonics_ylm::kDefaultMaxCores;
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

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx,
                                  const spherical_harmonics_ylm::SphericalHarmonicsTilingPlan& plan)
{
    SphericalHarmonicsYlmTilingData data;
    data.set_totalDirs(plan.totalDirs);
    data.set_lmax(plan.lmax);
    data.set_outDim(plan.outDim);
    data.set_blockDim(plan.blockDim);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(plan.blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    const gert::Shape* dirShape = ctx->GetInputShape(0);
    gert::Shape* outShape = ctx->GetOutputShape(0);
    int64_t lmax = 3;
    if (dirShape == nullptr || outShape == nullptr || dirShape->GetDimNum() != 4U || dirShape->GetDim(3) != 3 ||
        !ReadLmax(ctx->GetAttrs(), &lmax) || lmax < 0 || lmax > spherical_harmonics_ylm::kMaxLmax)
    {
        return ge::GRAPH_FAILED;
    }
    outShape->SetDimNum(4);
    outShape->SetDim(0, dirShape->GetDim(0));
    outShape->SetDim(1, dirShape->GetDim(1));
    outShape->SetDim(2, dirShape->GetDim(2));
    outShape->SetDim(3, (lmax + 1) * (lmax + 1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t totalDirs = 0;
    int64_t lmax = 3;
    if (!ValidateDirShape(ctx->GetInputShape(0)->GetStorageShape(), &totalDirs) || !ReadLmax(ctx->GetAttrs(), &lmax))
    {
        return ge::GRAPH_FAILED;
    }
    spherical_harmonics_ylm::SphericalHarmonicsTilingPlan plan{};
    if (!spherical_harmonics_ylm::PlanSphericalHarmonicsYlm(totalDirs, lmax, ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define SPHERICAL_HARMONICS_YLM_OPP
#include "spherical_harmonics_ylm_def.h"
