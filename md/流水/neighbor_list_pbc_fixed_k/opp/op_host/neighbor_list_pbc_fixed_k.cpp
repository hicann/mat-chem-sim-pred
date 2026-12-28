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
#include "neighbor_list_pbc_fixed_k_tiling.h"

namespace ge
{
static ge::graphStatus InferNeighborListPbcFixedKShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto* idxShape = context->GetOutputShape(0);
    auto* distShape = context->GetOutputShape(1);
    auto* numShape = context->GetOutputShape(2);
    if (idxShape == nullptr || distShape == nullptr || numShape == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* pShape = context->GetInputShape(0);
    const int64_t* kAttr = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (pShape->GetDimNum() != 3U || pShape->GetDim(2) != 3 || kAttr == nullptr || *kAttr <= 0)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t b = pShape->GetDim(0);
    const int64_t n = pShape->GetDim(1);
    const int64_t k = *kAttr;

    idxShape->SetDimNum(3U);
    idxShape->SetDim(0, b);
    idxShape->SetDim(1, n);
    idxShape->SetDim(2, k);
    distShape->SetDimNum(3U);
    distShape->SetDim(0, b);
    distShape->SetDim(1, n);
    distShape->SetDim(2, k);
    numShape->SetDimNum(2U);
    numShape->SetDim(0, b);
    numShape->SetDim(1, n);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferNeighborListPbcFixedKDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_INT32) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(2, ge::DT_INT32) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(NeighborListPbcFixedKTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(int32_t, nChunks);
    TILING_DATA_FIELD_DEF(int64_t, bsz);
    TILING_DATA_FIELD_DEF(int64_t, natoms);
    TILING_DATA_FIELD_DEF(int64_t, kLim);
    TILING_DATA_FIELD_DEF(float, rCut);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(NeighborListPbcFixedK, NeighborListPbcFixedKTilingData)

static bool ValidateContextPtrs(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return false;
    }
    const bool badIn = (context->GetInputShape(0) == nullptr) || (context->GetInputShape(1) == nullptr);
    const bool badOut = (context->GetOutputShape(0) == nullptr) || (context->GetOutputShape(1) == nullptr) ||
                        (context->GetOutputShape(2) == nullptr);
    return !badIn && !badOut;
}

static bool ValidateShapeRanks(const gert::Shape& pShape, const gert::Shape& bShape,
                               const gert::Shape& iShape, const gert::Shape& dShape,
                               const gert::Shape& nShape)
{
    const bool badIn = (pShape.GetDimNum() != 3U) || (pShape.GetDim(2) != 3) ||
                       (bShape.GetDimNum() != 3U) || (bShape.GetDim(1) != 3) || (bShape.GetDim(2) != 3);
    const bool badOut = (iShape.GetDimNum() != 3U) || (dShape.GetDimNum() != 3U) || (nShape.GetDimNum() != 2U);
    return !badIn && !badOut;
}

static bool ParseAndValidateDims(gert::TilingContext* context, int64_t& b, int64_t& n, int64_t& k, float& rCutVal)
{
    const auto& pShape = context->GetInputShape(0)->GetStorageShape();
    const auto& bShape = context->GetInputShape(1)->GetStorageShape();
    const auto& iShape = context->GetOutputShape(0)->GetStorageShape();
    const auto& dShape = context->GetOutputShape(1)->GetStorageShape();
    const auto& nShape = context->GetOutputShape(2)->GetStorageShape();
    if (!ValidateShapeRanks(pShape, bShape, iShape, dShape, nShape))
    {
        return false;
    }
    const float* rCut = context->GetAttrs()->GetAttrPointer<float>(0);
    const int64_t* kAttr = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (rCut == nullptr || kAttr == nullptr)
    {
        return false;
    }
    b = pShape.GetDim(0);
    n = pShape.GetDim(1);
    k = *kAttr;
    rCutVal = *rCut;
    const bool badIdx = (bShape.GetDim(0) != b) || (iShape.GetDim(0) != b) ||
                        (iShape.GetDim(1) != n) || (iShape.GetDim(2) != k);
    const bool badDistNum = (dShape.GetDim(0) != b) || (dShape.GetDim(1) != n) || (dShape.GetDim(2) != k) ||
                            (nShape.GetDim(0) != b) || (nShape.GetDim(1) != n);
    return !badIdx && !badDistNum;
}

static ge::graphStatus TileNeighborListPbcFixedK(gert::TilingContext* context)
{
    int64_t b = 0;
    int64_t n = 0;
    int64_t k = 0;
    float rCutVal = 0.0F;
    if (!ValidateContextPtrs(context) || !ParseAndValidateDims(context, b, n, k, rCutVal))
    {
        return ge::GRAPH_FAILED;
    }

    uint32_t hwAic = 20U;
    size_t libWs = 0U;
    if (context->GetPlatformInfo() != nullptr) {
        platform_ascendc::PlatformAscendC platInfo(context->GetPlatformInfo());
        hwAic = platInfo.GetCoreNumAic();
        libWs = platInfo.GetLibApiWorkSpaceSize();
    }
    NeighborListPbcFixedKTiling plan{};
    uint32_t blockDim = 1U;
    size_t extraWs = 0U;
    if (!pbc_fixedk_host_plan::BuildPlan(b, n, k, rCutVal, static_cast<int64_t>(hwAic), plan, blockDim, extraWs)) {
        return ge::GRAPH_FAILED;
    }

    NeighborListPbcFixedKTilingData tilingOut;
    tilingOut.set_kind(plan.kind);
    tilingOut.set_nChunks(plan.nChunks);
    tilingOut.set_bsz(plan.bsz);
    tilingOut.set_natoms(plan.natoms);
    tilingOut.set_kLim(plan.kLim);
    tilingOut.set_rCut(plan.rCut);

    size_t* wsSizes = context->GetWorkspaceSizes(1);
    auto* rawTiling = context->GetRawTilingData();
    const size_t payloadSize = tilingOut.GetDataSize();
    if (wsSizes == nullptr || rawTiling == nullptr || rawTiling->GetCapacity() < payloadSize) {
        return ge::GRAPH_FAILED;
    }
    wsSizes[0] = libWs + extraWs;
    context->SetBlockDim(blockDim);
    tilingOut.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(payloadSize);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

#define NEIGHBOR_LIST_PBC_FIXED_K_OPP
#include "neighbor_list_pbc_fixed_k_def.h"
