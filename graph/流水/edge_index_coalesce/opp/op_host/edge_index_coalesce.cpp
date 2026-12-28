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
#include "edge_index_coalesce_tiling.h"

namespace ge
{
static bool HasValidInferIO(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return false;
    }
    const bool inputsOk = (context->GetInputShape(0) != nullptr) && (context->GetInputShape(2) != nullptr);
    const bool out01Ok = (context->GetOutputShape(0) != nullptr) && (context->GetOutputShape(1) != nullptr);
    const bool out23Ok = (context->GetOutputShape(2) != nullptr) && (context->GetOutputShape(3) != nullptr);
    return inputsOk && out01Ok && out23Ok;
}

static ge::graphStatus InferEdgeIndexCoalesceShape(gert::InferShapeContext* context)
{
    if (!HasValidInferIO(context))
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* sShape = context->GetInputShape(0);
    const gert::Shape* aShape = context->GetInputShape(2);
    const int64_t* kp = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (sShape->GetDimNum() != 1U || aShape->GetDimNum() != 2U || kp == nullptr || *kp <= 0)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t k = sShape->GetDim(0);
    const int64_t d = aShape->GetDim(1);
    context->GetOutputShape(0)->SetDimNum(1U);
    context->GetOutputShape(0)->SetDim(0, *kp);
    context->GetOutputShape(1)->SetDimNum(1U);
    context->GetOutputShape(1)->SetDim(0, *kp);
    context->GetOutputShape(2)->SetDimNum(2U);
    context->GetOutputShape(2)->SetDim(0, *kp);
    context->GetOutputShape(2)->SetDim(1, d);
    context->GetOutputShape(3)->SetDimNum(1U);
    context->GetOutputShape(3)->SetDim(0, k);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferEdgeIndexCoalesceDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_INT32 ||
        context->GetInputDataType(2) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    const bool out01Ok = (context->SetOutputDataType(0, ge::DT_INT32) == ge::GRAPH_SUCCESS) &&
                         (context->SetOutputDataType(1, ge::DT_INT32) == ge::GRAPH_SUCCESS);
    const bool out23Ok = (context->SetOutputDataType(2, ge::DT_FLOAT) == ge::GRAPH_SUCCESS) &&
                         (context->SetOutputDataType(3, ge::DT_INT32) == ge::GRAPH_SUCCESS);
    return (out01Ok && out23Ok) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(EdgeIndexCoalesceTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(int32_t, k32);
    TILING_DATA_FIELD_DEF(int64_t, k);
    TILING_DATA_FIELD_DEF(int64_t, kp);
    TILING_DATA_FIELD_DEF(int64_t, d);
    TILING_DATA_FIELD_DEF(uint64_t, meta);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EdgeIndexCoalesce, EdgeIndexCoalesceTilingData)

static bool HasValidTilingIO(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return false;
    }
    const bool inOk = (context->GetInputShape(0) != nullptr) &&
                      (context->GetInputShape(1) != nullptr) &&
                      (context->GetInputShape(2) != nullptr);
    const bool out01Ok = (context->GetOutputShape(0) != nullptr) && (context->GetOutputShape(1) != nullptr);
    const bool out23Ok = (context->GetOutputShape(2) != nullptr) && (context->GetOutputShape(3) != nullptr);
    return inOk && out01Ok && out23Ok;
}

static bool ExtractAndValidateShapes(gert::TilingContext* context,
                                     int64_t& k, int64_t& kp, int64_t& d, int64_t& numNodesVal)
{
    const auto& sShape = context->GetInputShape(0)->GetStorageShape();
    const auto& tShape = context->GetInputShape(1)->GetStorageShape();
    const auto& aShape = context->GetInputShape(2)->GetStorageShape();
    const auto& osShape = context->GetOutputShape(0)->GetStorageShape();
    const auto& otShape = context->GetOutputShape(1)->GetStorageShape();
    const auto& oaShape = context->GetOutputShape(2)->GetStorageShape();
    const auto& invShape = context->GetOutputShape(3)->GetStorageShape();

    const int64_t* numNodes = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t* outEdges = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const bool attrsOk = (numNodes != nullptr) && (outEdges != nullptr);
    const bool inRanksOk = (sShape.GetDimNum() == 1U) && (tShape.GetDimNum() == 1U) && (aShape.GetDimNum() == 2U);
    const bool outRanksOk = (osShape.GetDimNum() == 1U) && (otShape.GetDimNum() == 1U) &&
                            (oaShape.GetDimNum() == 2U) && (invShape.GetDimNum() == 1U);
    if (!attrsOk || !inRanksOk || !outRanksOk)
    {
        return false;
    }
    k = sShape.GetDim(0);
    d = aShape.GetDim(1);
    kp = *outEdges;
    numNodesVal = *numNodes;
    const bool inDimsOk = (tShape.GetDim(0) == k) && (aShape.GetDim(0) == k) && (invShape.GetDim(0) == k);
    const bool outDimsOk = (osShape.GetDim(0) == kp) && (otShape.GetDim(0) == kp) &&
                           (oaShape.GetDim(0) == kp) && (oaShape.GetDim(1) == d);
    return inDimsOk && outDimsOk;
}

static ge::graphStatus CommitTilingData(gert::TilingContext* context, const EdgeIndexCoalesceTiling& plan,
                                        uint32_t blockDim, size_t sysWorkspace)
{
    EdgeIndexCoalesceTilingData data;
    data.set_kind(plan.kind);
    data.set_k32(plan.k32);
    data.set_k(plan.k);
    data.set_kp(plan.kp);
    data.set_d(plan.d);
    data.set_meta(plan.meta);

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

static ge::graphStatus TileEdgeIndexCoalesce(gert::TilingContext* context)
{
    int64_t k = 0;
    int64_t kp = 0;
    int64_t d = 0;
    int64_t numNodesVal = 0;
    if (!HasValidTilingIO(context) || !ExtractAndValidateShapes(context, k, kp, d, numNodesVal))
    {
        return ge::GRAPH_FAILED;
    }

    uint32_t aivCores = 40U;
    size_t sysWorkspace = 0U;
    if (context->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        aivCores = platform.GetCoreNumAiv();
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    EdgeIndexCoalesceTiling plan{};
    uint32_t blockDim = 1U;
    if (!coalesce_host_plan::BuildPlan(k, kp, d, numNodesVal, static_cast<int64_t>(aivCores), plan, blockDim))
    {
        return ge::GRAPH_FAILED;
    }
    return CommitTilingData(context, plan, blockDim, sysWorkspace);
}
}  // namespace optiling

#define EDGE_INDEX_COALESCE_OPP
#include "edge_index_coalesce_def.h"
