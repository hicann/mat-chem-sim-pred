/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "patch_embed_overlap_tiling.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(PatchEmbedOverlapTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, m);
    TILING_DATA_FIELD_DEF(uint32_t, l);
    TILING_DATA_FIELD_DEF(uint32_t, p);
    TILING_DATA_FIELD_DEF(uint32_t, d);
    TILING_DATA_FIELD_DEF(uint32_t, s);
    TILING_DATA_FIELD_DEF(uint32_t, padLast);
    TILING_DATA_FIELD_DEF(uint32_t, maskVal);
    TILING_DATA_FIELD_DEF(uint32_t, stepUnit);
    TILING_DATA_FIELD_DEF(uint32_t, baseB);
    TILING_DATA_FIELD_DEF(uint32_t, remB);
    TILING_DATA_FIELD_DEF(uint32_t, maskBaseB);
    TILING_DATA_FIELD_DEF(uint32_t, maskRemB);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(PatchEmbedOverlap, PatchEmbedOverlapTilingData)

static ge::graphStatus TilingPatchEmbedOverlap(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    if (xShape.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* patchLenPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto* stridePtr = attrs->GetAttrPointer<int64_t>(1);
    const auto* padPtr = attrs->GetStr(2);
    const int64_t patchLen = (patchLenPtr != nullptr) ? *patchLenPtr : peo_tiling::kDefaultPatchLen;
    const int64_t stride = (stridePtr != nullptr) ? *stridePtr : peo_tiling::kDefaultStride;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());

    peo_tiling::Params params;
    if (!peo_tiling::ValidateAndCompute(
            xShape.GetDim(0), xShape.GetDim(1), xShape.GetDim(2), patchLen, stride, padPtr, coreNum, params)) {
        return ge::GRAPH_FAILED;
    }

    PatchEmbedOverlapTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(params.m));
    tiling.set_l(static_cast<uint32_t>(params.l));
    tiling.set_p(static_cast<uint32_t>(params.p));
    tiling.set_d(static_cast<uint32_t>(params.patchLen));
    tiling.set_s(static_cast<uint32_t>(params.stride));
    tiling.set_padLast(params.padLast);
    tiling.set_maskVal(params.maskVal);
    tiling.set_stepUnit(params.stepUnit);
    tiling.set_baseB(params.baseB);
    tiling.set_remB(params.remB);
    tiling.set_maskBaseB(params.maskBaseB);
    tiling.set_maskRemB(params.maskRemB);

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

static graphStatus InferPatchEmbedOverlapShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return GRAPH_FAILED;
    }
    const auto* xShape = context->GetInputShape(0);
    if (xShape->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* patchLenPtr = attrs->GetAttrPointer<int64_t>(0);
    const auto* stridePtr = attrs->GetAttrPointer<int64_t>(1);
    const auto* padPtr = attrs->GetStr(2);
    const int64_t patchLen = (patchLenPtr != nullptr) ? *patchLenPtr : peo_tiling::kDefaultPatchLen;
    const int64_t stride = (stridePtr != nullptr) ? *stridePtr : peo_tiling::kDefaultStride;
    peo_tiling::Params params;
    if (!peo_tiling::ValidateAndCompute(
            xShape->GetDim(0), xShape->GetDim(1), xShape->GetDim(2), patchLen, stride, padPtr, 1, params)) {
        return GRAPH_FAILED;
    }
    auto* zShape = context->GetOutputShape(0);
    auto* mShape = context->GetOutputShape(1);
    if (zShape == nullptr || mShape == nullptr) {
        return GRAPH_FAILED;
    }
    zShape->SetDimNum(4);
    zShape->SetDim(0, params.b);
    zShape->SetDim(1, params.c);
    zShape->SetDim(2, params.p);
    zShape->SetDim(3, params.patchLen);
    mShape->SetDimNum(3);
    mShape->SetDim(0, params.b);
    mShape->SetDim(1, params.c);
    mShape->SetDim(2, params.p);
    return GRAPH_SUCCESS;
}

static graphStatus InferPatchEmbedOverlapDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, context->GetInputDataType(0)) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(1, DT_INT8) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

}  // namespace ge

#define PEO_OPP_BUILD
#include "patch_embed_overlap_def.h"
