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

#include "edge_index_coalesce_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(EdgeIndexCoalesceTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numEdges);
TILING_DATA_FIELD_DEF(uint32_t, attrDim);
TILING_DATA_FIELD_DEF(uint32_t, numNodes);
TILING_DATA_FIELD_DEF(uint32_t, outCap);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, reserved0);
TILING_DATA_FIELD_DEF(uint32_t, reserved1);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(EdgeIndexCoalesce, EdgeIndexCoalesceTilingData)

namespace
{

bool ReadNumNodesAttr(const gert::RuntimeAttrs* attrs, int64_t* numNodes)
{
    if (attrs == nullptr || numNodes == nullptr)
    {
        return false;
    }
    const int64_t* nnPtr = attrs->GetAttrPointer<int64_t>(0);
    if (nnPtr == nullptr)
    {
        return false;
    }
    *numNodes = *nnPtr;
    return true;
}

bool ValidateInputShapes(const gert::Shape* sSrc, const gert::Shape* sDst, const gert::Shape* sAttr, int64_t* numEdges,
                         int64_t* attrDim)
{
    if (sSrc == nullptr || sDst == nullptr || sAttr == nullptr)
    {
        return false;
    }
    if (sSrc->GetDimNum() != 1U || sDst->GetDimNum() != 1U || sAttr->GetDimNum() != 2U)
    {
        return false;
    }
    const int64_t k = sSrc->GetDim(0);
    const int64_t d = sAttr->GetDim(1);
    if (sDst->GetDim(0) != k || sAttr->GetDim(0) != k)
    {
        return false;
    }
    *numEdges = k;
    *attrDim = d;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t k = 0;
    int64_t d = 0;
    if (!ValidateInputShapes(ctx->GetInputShape(0), ctx->GetInputShape(1), ctx->GetInputShape(2), &k, &d))
    {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outSrc = ctx->GetOutputShape(0);
    gert::Shape* outDst = ctx->GetOutputShape(1);
    gert::Shape* outAttr = ctx->GetOutputShape(2);
    gert::Shape* inv = ctx->GetOutputShape(3);
    if (outSrc == nullptr || outDst == nullptr || outAttr == nullptr || inv == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t dynK = (k == 0) ? 0 : -1;
    outSrc->SetDimNum(1);
    outSrc->SetDim(0, dynK);
    outDst->SetDimNum(1);
    outDst->SetDim(0, dynK);
    outAttr->SetDimNum(2);
    outAttr->SetDim(0, dynK);
    outAttr->SetDim(1, d);
    inv->SetDimNum(1);
    inv->SetDim(0, k);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputDataType(0) != ge::DT_INT32 || ctx->GetInputDataType(1) != ge::DT_INT32 ||
        ctx->GetInputDataType(2) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_INT32);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    ctx->SetOutputDataType(2, ge::DT_FLOAT);
    ctx->SetOutputDataType(3, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WriteTiling(gert::TilingContext* ctx, const edge_index_coalesce::EdgeIndexCoalesceTilingPlan& plan,
                            uint64_t userWsBytes)
{
    EdgeIndexCoalesceTilingData data;
    data.set_numEdges(plan.numEdges);
    data.set_attrDim(plan.attrDim);
    data.set_numNodes(plan.numNodes);
    data.set_outCap(plan.outCap);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    data.set_reserved0(plan.reserved0);
    data.set_reserved1(plan.reserved1);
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
        ctx->GetInputShape(2) == nullptr || ctx->GetOutputShape(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t k = 0;
    int64_t d = 0;
    int64_t numNodes = 0;
    const gert::Shape& outSrcS = ctx->GetOutputShape(0)->GetStorageShape();
    const bool shapesOk =
        ValidateInputShapes(&ctx->GetInputShape(0)->GetStorageShape(), &ctx->GetInputShape(1)->GetStorageShape(),
                            &ctx->GetInputShape(2)->GetStorageShape(), &k, &d);
    if (!shapesOk || outSrcS.GetDimNum() != 1U || !ReadNumNodesAttr(ctx->GetAttrs(), &numNodes))
    {
        return ge::GRAPH_FAILED;
    }
    edge_index_coalesce::EdgeIndexCoalesceTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!edge_index_coalesce::PlanEdgeIndexCoalesce(k, d, numNodes, outSrcS.GetDim(0), &plan, &userWs))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTiling(ctx, plan, userWs);
}

}  // namespace
}  // namespace optiling

#define EDGE_INDEX_COALESCE_OPP
#include "edge_index_coalesce_def.h"
