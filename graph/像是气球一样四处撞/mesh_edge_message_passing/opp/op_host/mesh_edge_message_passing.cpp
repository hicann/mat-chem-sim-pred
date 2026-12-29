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

#include "mesh_edge_message_passing_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(MeshEdgeMessagePassingTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numNodes);
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, dimNode);
TILING_DATA_FIELD_DEF(uint32_t, dimEdge);
TILING_DATA_FIELD_DEF(uint32_t, act);
TILING_DATA_FIELD_DEF(uint32_t, residual);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MeshEdgeMessagePassing, MeshEdgeMessagePassingTilingData)

namespace
{

bool ReadMempAttrs(const gert::RuntimeAttrs* attrs, int64_t* act, bool* residual)
{
    if (attrs == nullptr || act == nullptr || residual == nullptr)
    {
        return false;
    }
    const int64_t* actPtr = attrs->GetAttrPointer<int64_t>(0);
    const bool* resPtr = attrs->GetAttrPointer<bool>(1);
    *act = (actPtr != nullptr) ? *actPtr : 0;
    *residual = (resPtr != nullptr) ? *resPtr : true;
    return true;
}

bool IsShapeRank(const gert::Shape* shape, size_t rank) { return shape != nullptr && shape->GetDimNum() == rank; }

bool CheckEdgeDims(const gert::Shape* sIdx, const gert::Shape* sEa, const gert::Shape* sWe, const gert::Shape* sBe,
                   int64_t e, int64_t dn, int64_t de)
{
    return sIdx->GetDim(0) == 2 && sEa->GetDim(0) == e && sWe->GetDim(0) == 2 * dn + de && sWe->GetDim(1) == de &&
           sBe->GetDim(0) == de;
}

bool CheckNodeDims(const gert::Shape* sWn, const gert::Shape* sBn, int64_t dn, int64_t de)
{
    return sWn->GetDim(0) == dn + de && sWn->GetDim(1) == dn && sBn->GetDim(0) == dn;
}

bool ValidateShapes(const gert::Shape* sNode, const gert::Shape* sIdx, const gert::Shape* sEa, const gert::Shape* sWe,
                    const gert::Shape* sBe, const gert::Shape* sWn, const gert::Shape* sBn, int64_t* numNodes,
                    int64_t* numEdges, int64_t* dimNode, int64_t* dimEdge)
{
    const bool ranksOk = IsShapeRank(sNode, 2U) && IsShapeRank(sIdx, 2U) && IsShapeRank(sEa, 2U) &&
                         IsShapeRank(sWe, 2U) && IsShapeRank(sBe, 1U) && IsShapeRank(sWn, 2U) && IsShapeRank(sBn, 1U);
    if (!ranksOk)
    {
        return false;
    }
    const int64_t n = sNode->GetDim(0);
    const int64_t dn = sNode->GetDim(1);
    const int64_t e = sIdx->GetDim(1);
    const int64_t de = sEa->GetDim(1);
    if (!CheckEdgeDims(sIdx, sEa, sWe, sBe, e, dn, de) || !CheckNodeDims(sWn, sBn, dn, de))
    {
        return false;
    }
    *numNodes = n;
    *numEdges = e;
    *dimNode = dn;
    *dimEdge = de;
    return true;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t avail = mesh_edge_message_passing::kDefaultMaxCores;
    if (ctx != nullptr && ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
        const uint32_t aiv = plat.GetCoreNumAiv();
        if (aiv > 0U)
        {
            avail = aiv;
        }
    }
    return avail;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t n = 0;
    int64_t e = 0;
    int64_t dn = 0;
    int64_t de = 0;
    if (!ValidateShapes(ctx->GetInputShape(0), ctx->GetInputShape(1), ctx->GetInputShape(2), ctx->GetInputShape(3),
                        ctx->GetInputShape(4), ctx->GetInputShape(5), ctx->GetInputShape(6), &n, &e, &dn, &de))
    {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* nodeOut = ctx->GetOutputShape(0);
    gert::Shape* edgeOut = ctx->GetOutputShape(1);
    if (nodeOut == nullptr || edgeOut == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    nodeOut->SetDimNum(2);
    nodeOut->SetDim(0, n);
    nodeOut->SetDim(1, dn);
    edgeOut->SetDimNum(2);
    edgeOut->SetDim(0, e);
    edgeOut->SetDim(1, de);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputDataType(0) != ge::DT_FLOAT || ctx->GetInputDataType(1) != ge::DT_INT32 ||
        ctx->GetInputDataType(2) != ge::DT_FLOAT || ctx->GetInputDataType(3) != ge::DT_FLOAT ||
        ctx->GetInputDataType(4) != ge::DT_FLOAT || ctx->GetInputDataType(5) != ge::DT_FLOAT ||
        ctx->GetInputDataType(6) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WriteTiling(gert::TilingContext* ctx,
                            const mesh_edge_message_passing::MeshEdgeMessagePassingTilingPlan& plan,
                            uint64_t userWsBytes)
{
    MeshEdgeMessagePassingTilingData data;
    data.set_numNodes(plan.numNodes);
    data.set_numEdges(plan.numEdges);
    data.set_dimNode(plan.dimNode);
    data.set_dimEdge(plan.dimEdge);
    data.set_act(plan.act);
    data.set_residual(plan.residual);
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
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr ||
        ctx->GetInputShape(2) == nullptr || ctx->GetInputShape(3) == nullptr || ctx->GetInputShape(4) == nullptr ||
        ctx->GetInputShape(5) == nullptr || ctx->GetInputShape(6) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t n = 0;
    int64_t e = 0;
    int64_t dn = 0;
    int64_t de = 0;
    int64_t act = 0;
    bool residual = true;
    const bool shapesOk = ValidateShapes(&ctx->GetInputShape(0)->GetStorageShape(),
                                         &ctx->GetInputShape(1)->GetStorageShape(),
                                         &ctx->GetInputShape(2)->GetStorageShape(),
                                         &ctx->GetInputShape(3)->GetStorageShape(),
                                         &ctx->GetInputShape(4)->GetStorageShape(),
                                         &ctx->GetInputShape(5)->GetStorageShape(),
                                         &ctx->GetInputShape(6)->GetStorageShape(), &n, &e, &dn, &de);
    if (!shapesOk || !ReadMempAttrs(ctx->GetAttrs(), &act, &residual))
    {
        return ge::GRAPH_FAILED;
    }
    mesh_edge_message_passing::MeshEdgeMessagePassingTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!mesh_edge_message_passing::PlanMeshEdgeMessagePassing(n, e, dn, de, act, residual, ResolveCoreNum(ctx), &plan,
                                                               &userWs))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTiling(ctx, plan, userWs);
}

}  // namespace
}  // namespace optiling

#define MESH_EDGE_MESSAGE_PASSING_OPP
#include "mesh_edge_message_passing_def.h"
