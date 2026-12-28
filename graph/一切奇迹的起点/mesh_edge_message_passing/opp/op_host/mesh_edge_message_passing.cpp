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
#include <limits>
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "mesh_edge_message_passing_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(MeshEdgeMessagePassingTilingData)
    TILING_DATA_FIELD_DEF(int32_t, numNodes);
    TILING_DATA_FIELD_DEF(int32_t, numEdges);
    TILING_DATA_FIELD_DEF(int32_t, dimN);
    TILING_DATA_FIELD_DEF(int32_t, dimE);
    TILING_DATA_FIELD_DEF(int32_t, actMode);
    TILING_DATA_FIELD_DEF(int32_t, useRes);
    TILING_DATA_FIELD_DEF(int32_t, routePath);
    TILING_DATA_FIELD_DEF(int32_t, subMode);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MeshEdgeMessagePassing, MeshEdgeMessagePassingTilingData);

namespace {

bool CheckDimRange(int64_t val)
{
    return val > 0 && val <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
}

bool ValidateMeRanks(
    const gert::Shape& sNode, const gert::Shape& sEi, const gert::Shape& sEa,
    const gert::Shape& sWe, const gert::Shape& sBe, const gert::Shape& sWn, const gert::Shape& sBn)
{
    if (sNode.GetDimNum() != 2 || sEi.GetDimNum() != 2 || sEa.GetDimNum() != 2) {
        return false;
    }
    return sWe.GetDimNum() == 2 && sBe.GetDimNum() == 1 && sWn.GetDimNum() == 2 && sBn.GetDimNum() == 1;
}

bool ValidateMeShapes(
    const gert::Shape& sNode, const gert::Shape& sEi, const gert::Shape& sEa,
    const gert::Shape& sWe, const gert::Shape& sBe, const gert::Shape& sWn, const gert::Shape& sBn)
{
    if (!ValidateMeRanks(sNode, sEi, sEa, sWe, sBe, sWn, sBn)) {
        return false;
    }
    int64_t n = sNode.GetDim(0);
    int64_t dn = sNode.GetDim(1);
    int64_t e = sEa.GetDim(0);
    int64_t de = sEa.GetDim(1);
    if (!CheckDimRange(n) || !CheckDimRange(e) || !CheckDimRange(dn) || !CheckDimRange(de)) {
        return false;
    }
    bool eiOk = (sEi.GetDim(0) == 2) && (sEi.GetDim(1) == e);
    bool weOk = (sWe.GetDim(0) == 2 * dn + de) && (sWe.GetDim(1) == de) && (sBe.GetDim(0) == de);
    bool wnOk = (sWn.GetDim(0) == dn + de) && (sWn.GetDim(1) == dn) && (sBn.GetDim(0) == dn);
    return eiOk && weOk && wnOk;
}

bool ExtractTilingContext(gert::TilingContext* ctx, MeshEdgeMpTiling& plan)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr || ctx->GetPlatformInfo() == nullptr) {
        return false;
    }
    const auto* in0 = ctx->GetInputShape(0);
    const auto* in1 = ctx->GetInputShape(1);
    const auto* in2 = ctx->GetInputShape(2);
    const auto* in3 = ctx->GetInputShape(3);
    const auto* in4 = ctx->GetInputShape(4);
    const auto* in5 = ctx->GetInputShape(5);
    const auto* in6 = ctx->GetInputShape(6);
    if (in0 == nullptr || in1 == nullptr || in2 == nullptr || in3 == nullptr) {
        return false;
    }
    if (in4 == nullptr || in5 == nullptr || in6 == nullptr) {
        return false;
    }
    const auto& sNode = in0->GetStorageShape();
    const auto& sEa = in2->GetStorageShape();
    bool ok = ValidateMeShapes(sNode, in1->GetStorageShape(), sEa,
                               in3->GetStorageShape(), in4->GetStorageShape(),
                               in5->GetStorageShape(), in6->GetStorageShape());
    const int64_t* actPtr = ctx->GetAttrs()->GetInt(0);
    const bool* resPtr = ctx->GetAttrs()->GetBool(1);
    if (!ok || actPtr == nullptr || resPtr == nullptr) {
        return false;
    }
    if (*actPtr != 0 && *actPtr != 1) {
        return false;
    }
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    int32_t aicNum = static_cast<int32_t>(platform.GetCoreNumAic());
    return me_mp_plan::PlanMeshEdgeMpTiling(
        static_cast<int32_t>(sNode.GetDim(0)), static_cast<int32_t>(sEa.GetDim(0)),
        static_cast<int32_t>(sNode.GetDim(1)), static_cast<int32_t>(sEa.GetDim(1)),
        static_cast<int32_t>(*actPtr), *resPtr, aicNum, plan);
}

ge::graphStatus TilingMeFunc(gert::TilingContext* ctx)
{
    MeshEdgeMpTiling plan{};
    if (!ExtractTilingContext(ctx, plan)) {
        return ge::GRAPH_FAILED;
    }
    auto* raw = ctx->GetRawTilingData();
    auto* ws = ctx->GetWorkspaceSizes(1);
    MeshEdgeMessagePassingTilingData data;
    if (raw == nullptr || raw->GetData() == nullptr || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.set_numNodes(plan.numNodes);
    data.set_numEdges(plan.numEdges);
    data.set_dimN(plan.dimN);
    data.set_dimE(plan.dimE);
    data.set_actMode(plan.actMode);
    data.set_useRes(plan.useRes);
    data.set_routePath(plan.routePath);
    data.set_subMode(plan.subMode);
    platform_ascendc::PlatformAscendC plat(ctx->GetPlatformInfo());
    ws[0] = static_cast<size_t>(plat.GetLibApiWorkSpaceSize());
    ctx->SetBlockDim(static_cast<uint32_t>(plan.blockDim));
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferMeShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* nodeShape = ctx->GetInputShape(0);
    const auto* eaShape = ctx->GetInputShape(2);
    auto* outNode = ctx->GetOutputShape(0);
    auto* outEdge = ctx->GetOutputShape(1);
    if (nodeShape == nullptr || eaShape == nullptr || outNode == nullptr || outEdge == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (nodeShape->GetDimNum() != 2 || eaShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    *outNode = *nodeShape;
    *outEdge = *eaShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferMeDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

}

}

namespace ops {

static void SetupMePort(OpParamDef& port, ge::DataType dtype)
{
    port.ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}

class MeshEdgeMessagePassing : public OpDef {
public:
    explicit MeshEdgeMessagePassing(const char* name) : OpDef(name)
    {
        SetupMePort(this->Input("node"), ge::DT_FLOAT);
        SetupMePort(this->Input("edge_index"), ge::DT_INT32);
        SetupMePort(this->Input("edge_attr"), ge::DT_FLOAT);
        SetupMePort(this->Input("we"), ge::DT_FLOAT);
        SetupMePort(this->Input("be"), ge::DT_FLOAT);
        SetupMePort(this->Input("wn"), ge::DT_FLOAT);
        SetupMePort(this->Input("bn"), ge::DT_FLOAT);
        SetupMePort(this->Output("node_out"), ge::DT_FLOAT);
        SetupMePort(this->Output("edge_out"), ge::DT_FLOAT);
        this->Attr("act").AttrType(REQUIRED).Int();
        this->Attr("residual").AttrType(REQUIRED).Bool();
        this->SetInferShape(optiling::InferMeShape).SetInferDataType(optiling::InferMeDataType);
        this->AICore().SetTiling(optiling::TilingMeFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(MeshEdgeMessagePassing);

}
