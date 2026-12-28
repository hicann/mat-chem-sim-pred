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
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(EdgeIndexCoalesceTilingData)
    TILING_DATA_FIELD_DEF(int64_t, numEdges);
    TILING_DATA_FIELD_DEF(int64_t, numUnique);
    TILING_DATA_FIELD_DEF(int64_t, attrDim);
    TILING_DATA_FIELD_DEF(int64_t, numNodes);
    TILING_DATA_FIELD_DEF(int32_t, hasAttr);
    TILING_DATA_FIELD_DEF(int32_t, routeId);
    TILING_DATA_FIELD_DEF(int32_t, padN);
    TILING_DATA_FIELD_DEF(int32_t, fixedD);
    TILING_DATA_FIELD_DEF(int32_t, largeNodes);
    TILING_DATA_FIELD_DEF(int32_t, blocks);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EdgeIndexCoalesce, EdgeIndexCoalesceTilingData);

namespace {

bool ValidateCoreEcShapes(gert::TilingContext* ctx, int64_t& k, int64_t& kp)
{
    const auto* srcSp = ctx->GetInputShape(0);
    const auto* dstSp = ctx->GetInputShape(1);
    const auto* outSrcSp = ctx->GetOutputShape(0);
    const auto* outDstSp = ctx->GetOutputShape(1);
    const auto* invSp = ctx->GetOutputShape(3);
    if (srcSp == nullptr || dstSp == nullptr || outSrcSp == nullptr || outDstSp == nullptr) {
        return false;
    }
    if (invSp == nullptr) {
        return false;
    }
    const auto& sSrc = srcSp->GetStorageShape();
    const auto& sDst = dstSp->GetStorageShape();
    const auto& sOutSrc = outSrcSp->GetStorageShape();
    const auto& sOutDst = outDstSp->GetStorageShape();
    const auto& sInv = invSp->GetStorageShape();
    if (sSrc.GetDimNum() != 1 || sDst.GetDimNum() != 1 || sOutSrc.GetDimNum() != 1) {
        return false;
    }
    k = sSrc.GetDim(0);
    kp = sOutSrc.GetDim(0);
    if (sDst.GetDim(0) != k || sOutDst.GetDimNum() != 1 || sOutDst.GetDim(0) != kp) {
        return false;
    }
    return sInv.GetDimNum() == 1 && sInv.GetDim(0) == k;
}

bool ReadOptionalAttrDim(gert::TilingContext* ctx, int64_t k, int64_t kp, bool& hasAttr, int64_t& d)
{
    hasAttr = false;
    d = 0;
    const auto* attrSp = ctx->GetOptionalInputShape(2);
    const auto* outAttrSp = ctx->GetOutputShape(2);
    if (attrSp == nullptr || outAttrSp == nullptr) {
        return true;
    }
    const auto& sAttr = attrSp->GetStorageShape();
    const auto& sOutAttr = outAttrSp->GetStorageShape();
    if (sAttr.GetDimNum() < 2 || sOutAttr.GetDimNum() < 2 || sAttr.GetDim(1) <= 0) {
        return true;
    }
    if (sAttr.GetDim(0) != k || sOutAttr.GetDim(0) != kp || sOutAttr.GetDim(1) != sAttr.GetDim(1)) {
        return false;
    }
    hasAttr = true;
    d = sAttr.GetDim(1);
    return true;
}

bool ExtractEcContext(gert::TilingContext* ctx, EdgeCoalesceTiling& plan)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr || ctx->GetPlatformInfo() == nullptr) {
        return false;
    }
    int64_t k = 0;
    int64_t kp = 0;
    if (!ValidateCoreEcShapes(ctx, k, kp)) {
        return false;
    }
    const int64_t* numNodesPtr = ctx->GetAttrs()->GetInt(0);
    if (numNodesPtr == nullptr || *numNodesPtr <= 0) {
        return false;
    }
    bool hasAttr = false;
    int64_t d = 0;
    if (!ReadOptionalAttrDim(ctx, k, kp, hasAttr, d)) {
        return false;
    }
    auto plat = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    int64_t aivNum = static_cast<int64_t>(plat.GetCoreNumAiv());
    return ec_plan::PlanEdgeCoalesceTiling(k, kp, d, *numNodesPtr, hasAttr, aivNum, plan);
}

ge::graphStatus TilingEcFunc(gert::TilingContext* ctx)
{
    EdgeCoalesceTiling plan{};
    if (!ExtractEcContext(ctx, plan)) {
        return ge::GRAPH_FAILED;
    }
    auto* raw = ctx->GetRawTilingData();
    auto* ws = ctx->GetWorkspaceSizes(1);
    EdgeIndexCoalesceTilingData data;
    if (raw == nullptr || raw->GetData() == nullptr || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.set_numEdges(plan.numEdges);
    data.set_numUnique(plan.numUnique);
    data.set_attrDim(plan.attrDim);
    data.set_numNodes(plan.numNodes);
    data.set_hasAttr(plan.hasAttr);
    data.set_routeId(plan.routeId);
    data.set_padN(plan.padN);
    data.set_fixedD(plan.fixedD);
    data.set_largeNodes(plan.largeNodes);
    data.set_blocks(plan.blockDim);
    ws[0] = 0;
    ctx->SetBlockDim(static_cast<uint32_t>(plan.blockDim));
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferEcShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* srcShape = ctx->GetInputShape(0);
    auto* outSrc = ctx->GetOutputShape(0);
    auto* outDst = ctx->GetOutputShape(1);
    auto* outAttr = ctx->GetOutputShape(2);
    auto* invShape = ctx->GetOutputShape(3);
    if (srcShape == nullptr || outSrc == nullptr || outDst == nullptr || outAttr == nullptr || invShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (srcShape->GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    int64_t k = srcShape->GetDim(0);
    int64_t kp = (outSrc->GetDimNum() == 1 && outSrc->GetDim(0) >= 0) ? outSrc->GetDim(0) : k;
    outSrc->SetDimNum(1);
    outSrc->SetDim(0, kp);
    outDst->SetDimNum(1);
    outDst->SetDim(0, kp);
    invShape->SetDimNum(1);
    invShape->SetDim(0, k);
    const auto* attrShape = ctx->GetOptionalInputShape(2);
    if (attrShape != nullptr && attrShape->GetDimNum() >= 2) {
        outAttr->SetDimNum(2);
        outAttr->SetDim(0, kp);
        outAttr->SetDim(1, attrShape->GetDim(1));
    } else if (outAttr->GetDimNum() != 2) {
        outAttr->SetDimNum(2);
        outAttr->SetDim(0, kp);
        outAttr->SetDim(1, 1);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferEcDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_INT32);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    ctx->SetOutputDataType(2, ge::DT_FLOAT);
    ctx->SetOutputDataType(3, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}

}

namespace ops {

static void ConfigEcPort(OpParamDef& port, Option ptype, ge::DataType dtype)
{
    port.ParamType(ptype).DataType({dtype}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}

class EdgeIndexCoalesce : public OpDef {
public:
    explicit EdgeIndexCoalesce(const char* name) : OpDef(name)
    {
        ConfigEcPort(this->Input("src"), REQUIRED, ge::DT_INT32);
        ConfigEcPort(this->Input("dst"), REQUIRED, ge::DT_INT32);
        ConfigEcPort(this->Input("attr"), OPTIONAL, ge::DT_FLOAT);
        ConfigEcPort(this->Output("out_src"), REQUIRED, ge::DT_INT32);
        ConfigEcPort(this->Output("out_dst"), REQUIRED, ge::DT_INT32);
        ConfigEcPort(this->Output("out_attr"), REQUIRED, ge::DT_FLOAT);
        ConfigEcPort(this->Output("inverse"), REQUIRED, ge::DT_INT32);
        this->Attr("num_nodes").AttrType(REQUIRED).Int();
        this->SetInferShape(optiling::InferEcShape).SetInferDataType(optiling::InferEcDataType);
        this->AICore().SetTiling(optiling::TilingEcFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(EdgeIndexCoalesce);

}
