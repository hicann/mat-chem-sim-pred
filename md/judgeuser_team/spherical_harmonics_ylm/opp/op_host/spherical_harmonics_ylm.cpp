/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_tiling.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SphericalHarmonicsYlmTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalDirs);
    TILING_DATA_FIELD_DEF(uint32_t, lmax);
    TILING_DATA_FIELD_DEF(uint32_t, baseB8);
    TILING_DATA_FIELD_DEF(uint32_t, remB8);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SphericalHarmonicsYlm, SphericalHarmonicsYlmTilingData)

static ge::graphStatus TilingSphericalHarmonicsYlm(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& dShape = context->GetInputShape(0)->GetStorageShape();
    if (dShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    const auto* lmaxPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t lmax = (lmaxPtr != nullptr) ? *lmaxPtr : ylm_tiling::kDefaultLmax;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());

    ylm_tiling::Params params;
    if (!ylm_tiling::ValidateAndCompute(
            dShape.GetDim(0), dShape.GetDim(1), dShape.GetDim(2), dShape.GetDim(3), lmax, coreNum, params)) {
        return ge::GRAPH_FAILED;
    }

    SphericalHarmonicsYlmTilingData tiling;
    tiling.set_totalDirs(params.totalDirs);
    tiling.set_lmax(params.lmax);
    tiling.set_baseB8(params.baseB8);
    tiling.set_remB8(params.remB8);

    auto* workspaces = context->GetWorkspaceSizes(1);
    auto* rawTiling = context->GetRawTilingData();
    if (workspaces == nullptr || rawTiling == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    context->SetBlockDim(params.blockDim);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferSphericalHarmonicsYlmShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return GRAPH_FAILED;
    }
    const auto* dShape = context->GetInputShape(0);
    if (dShape->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }
    const auto* lmaxPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t lmax = (lmaxPtr != nullptr) ? *lmaxPtr : ylm_tiling::kDefaultLmax;
    ylm_tiling::Params params;
    if (!ylm_tiling::ValidateAndCompute(
            dShape->GetDim(0), dShape->GetDim(1), dShape->GetDim(2), dShape->GetDim(3), lmax, 1, params)) {
        return GRAPH_FAILED;
    }
    auto* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return GRAPH_FAILED;
    }
    yShape->SetDimNum(4);
    yShape->SetDim(0, params.b);
    yShape->SetDim(1, params.n);
    yShape->SetDim(2, params.k);
    yShape->SetDim(3, static_cast<int64_t>(params.outC));
    return GRAPH_SUCCESS;
}

static graphStatus InferSphericalHarmonicsYlmDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

}  // namespace ge

#define YLM_OPP_BUILD
#include "spherical_harmonics_ylm_def.h"
