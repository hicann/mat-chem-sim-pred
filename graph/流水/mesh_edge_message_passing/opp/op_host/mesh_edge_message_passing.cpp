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
#include "mesh_edge_message_passing_tiling.h"

namespace ge
{
static ge::graphStatus InferMeshEdgeMessagePassingShape(gert::InferShapeContext* context)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const bool inOk = (context->GetInputShape(0) != nullptr) && (context->GetInputShape(2) != nullptr);
    const bool outOk = (context->GetOutputShape(0) != nullptr) && (context->GetOutputShape(1) != nullptr);
    if (!inOk || !outOk)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* nShape = context->GetInputShape(0);
    const gert::Shape* eShape = context->GetInputShape(2);
    if (nShape->GetDimNum() != 2U || eShape->GetDimNum() != 2U)
    {
        return ge::GRAPH_FAILED;
    }
    auto* noShape = context->GetOutputShape(0);
    auto* eoShape = context->GetOutputShape(1);
    noShape->SetDimNum(2U);
    noShape->SetDim(0, nShape->GetDim(0));
    noShape->SetDim(1, nShape->GetDim(1));
    eoShape->SetDimNum(2U);
    eoShape->SetDim(0, eShape->GetDim(0));
    eoShape->SetDim(1, eShape->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferMeshEdgeMessagePassingDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr || context->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(MeshEdgeMessagePassingTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(int32_t, n);
    TILING_DATA_FIELD_DEF(int32_t, e);
    TILING_DATA_FIELD_DEF(int32_t, dn);
    TILING_DATA_FIELD_DEF(int32_t, de);
    TILING_DATA_FIELD_DEF(int32_t, act);
    TILING_DATA_FIELD_DEF(int32_t, residual);
    TILING_DATA_FIELD_DEF(int32_t, workers);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MeshEdgeMessagePassing, MeshEdgeMessagePassingTilingData)

struct MeshShapeArgs
{
    int64_t n = 0;
    int64_t e = 0;
    int64_t dn = 0;
    int64_t de = 0;
    int64_t act = 0;
    bool residual = false;
};

static bool HasValidTilingIO(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return false;
    }
    for (size_t i = 0; i < 7U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return false;
        }
    }
    return (context->GetOutputShape(0) != nullptr) && (context->GetOutputShape(1) != nullptr);
}

static bool ValidateShapeRanks(gert::TilingContext* context)
{
    const auto& nShape = context->GetInputShape(0)->GetStorageShape();
    const auto& eiShape = context->GetInputShape(1)->GetStorageShape();
    const auto& eaShape = context->GetInputShape(2)->GetStorageShape();
    const auto& weShape = context->GetInputShape(3)->GetStorageShape();
    const auto& beShape = context->GetInputShape(4)->GetStorageShape();
    const auto& wnShape = context->GetInputShape(5)->GetStorageShape();
    const auto& bnShape = context->GetInputShape(6)->GetStorageShape();
    const auto& noShape = context->GetOutputShape(0)->GetStorageShape();
    const auto& eoShape = context->GetOutputShape(1)->GetStorageShape();

    const bool inRanks = (nShape.GetDimNum() == 2U) && (eiShape.GetDimNum() == 2U) && (eaShape.GetDimNum() == 2U);
    const bool wRanks = (weShape.GetDimNum() == 2U) && (beShape.GetDimNum() == 1U) &&
                        (wnShape.GetDimNum() == 2U) && (bnShape.GetDimNum() == 1U);
    const bool outRanks = (noShape.GetDimNum() == 2U) && (eoShape.GetDimNum() == 2U);
    return inRanks && wRanks && outRanks;
}

static bool ValidateRanksAndDims(gert::TilingContext* context, MeshShapeArgs& args)
{
    if (!ValidateShapeRanks(context))
    {
        return false;
    }
    const auto& nShape = context->GetInputShape(0)->GetStorageShape();
    const auto& eiShape = context->GetInputShape(1)->GetStorageShape();
    const auto& eaShape = context->GetInputShape(2)->GetStorageShape();
    const auto& weShape = context->GetInputShape(3)->GetStorageShape();
    const auto& beShape = context->GetInputShape(4)->GetStorageShape();
    const auto& wnShape = context->GetInputShape(5)->GetStorageShape();
    const auto& bnShape = context->GetInputShape(6)->GetStorageShape();
    const auto& noShape = context->GetOutputShape(0)->GetStorageShape();
    const auto& eoShape = context->GetOutputShape(1)->GetStorageShape();

    args.n = nShape.GetDim(0);
    args.dn = nShape.GetDim(1);
    args.e = eaShape.GetDim(0);
    args.de = eaShape.GetDim(1);
    const bool eiOk = (eiShape.GetDim(0) == 2) && (eiShape.GetDim(1) == args.e);
    const bool weOk = (weShape.GetDim(0) == 2 * args.dn + args.de) &&
                      (weShape.GetDim(1) == args.de) && (beShape.GetDim(0) == args.de);
    const bool wnOk = (wnShape.GetDim(0) == args.dn + args.de) &&
                      (wnShape.GetDim(1) == args.dn) && (bnShape.GetDim(0) == args.dn);
    const bool outDimsOk = (noShape.GetDim(0) == args.n) && (noShape.GetDim(1) == args.dn) &&
                           (eoShape.GetDim(0) == args.e) && (eoShape.GetDim(1) == args.de);
    return eiOk && weOk && wnOk && outDimsOk;
}

static ge::graphStatus CommitTilingData(gert::TilingContext* context, const MeshEdgeMessagePassingTiling& plan,
                                        uint32_t blockDim, size_t totalWorkspace)
{
    MeshEdgeMessagePassingTilingData data;
    data.set_kind(plan.kind);
    data.set_n(plan.n);
    data.set_e(plan.e);
    data.set_dn(plan.dn);
    data.set_de(plan.de);
    data.set_act(plan.act);
    data.set_residual(plan.residual);
    data.set_workers(plan.workers);

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize())
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = totalWorkspace;
    context->SetBlockDim(blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TileMeshEdgeMessagePassing(gert::TilingContext* context)
{
    MeshShapeArgs args{};
    if (!HasValidTilingIO(context) || !ValidateRanksAndDims(context, args))
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t* act = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const bool* residual = context->GetAttrs()->GetAttrPointer<bool>(1);
    if (act == nullptr || residual == nullptr)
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
    MeshEdgeMessagePassingTiling plan{};
    uint32_t blockDim = 1U;
    size_t userWs = 0U;
    if (!mesh_mp_host_plan::BuildPlan(args.n, args.e, args.dn, args.de, *act, *residual,
                                      static_cast<int64_t>(aicCores), plan, blockDim, userWs))
    {
        return ge::GRAPH_FAILED;
    }
    return CommitTilingData(context, plan, blockDim, sysWorkspace + userWs);
}
}  // namespace optiling

#define MESH_EDGE_MESSAGE_PASSING_OPP
#include "mesh_edge_message_passing_def.h"
