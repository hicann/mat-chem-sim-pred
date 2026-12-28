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
#include "body_slice_extract_tiling.h"

namespace ge
{
static ge::graphStatus InferBodySliceExtractShape(gert::InferShapeContext* context)
{
    const bool badCtx = (context == nullptr) || (context->GetInputShape(0) == nullptr) ||
                        (context->GetOutputShape(0) == nullptr);
    if (badCtx || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const int64_t* s1 = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t* s2 = context->GetAttrs()->GetAttrPointer<int64_t>(3);
    const int64_t* s3 = context->GetAttrs()->GetAttrPointer<int64_t>(4);
    const bool nullAttr = (s1 == nullptr) || (s2 == nullptr) || (s3 == nullptr);
    if (xShape->GetDimNum() != 4U || nullAttr) {
        return ge::GRAPH_FAILED;
    }
    if (*s1 <= 0 || *s2 <= 0 || *s3 <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto* yShape = context->GetOutputShape(0);
    yShape->SetDimNum(4U);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, *s1);
    yShape->SetDim(2, *s2);
    yShape->SetDim(3, *s3);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferBodySliceExtractDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dt = context->GetInputDataType(0);
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, dt);
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(BodySliceExtractTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(int32_t, flags);
    TILING_DATA_FIELD_DEF(uint32_t, padU32);
    TILING_DATA_FIELD_DEF(uint64_t, a0);
    TILING_DATA_FIELD_DEF(uint64_t, a1);
    TILING_DATA_FIELD_DEF(uint64_t, a2);
    TILING_DATA_FIELD_DEF(uint64_t, a3);
    TILING_DATA_FIELD_DEF(int64_t, b);
    TILING_DATA_FIELD_DEF(int64_t, d1);
    TILING_DATA_FIELD_DEF(int64_t, d2);
    TILING_DATA_FIELD_DEF(int64_t, d3);
    TILING_DATA_FIELD_DEF(int64_t, s1);
    TILING_DATA_FIELD_DEF(int64_t, s2);
    TILING_DATA_FIELD_DEF(int64_t, s3);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BodySliceExtract, BodySliceExtractTilingData)

struct ParsedTilingInputs
{
    int64_t b;
    int64_t d1;
    int64_t d2;
    int64_t d3;
    int64_t s1;
    int64_t s2;
    int64_t s3;
    int64_t padMode;
    float padValue;
    bool isF16;
};

static bool HasRequiredPointers(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return false;
    }
    const bool in01Ok = (context->GetInputShape(0) != nullptr) && (context->GetInputShape(1) != nullptr);
    const bool in23Ok = (context->GetInputShape(2) != nullptr) && (context->GetInputShape(3) != nullptr);
    const bool outOk = (context->GetOutputShape(0) != nullptr) && (context->GetInputDesc(0) != nullptr);
    return in01Ok && in23Ok && outOk;
}

static bool ValidateShapes(gert::TilingContext* context, ParsedTilingInputs& out)
{
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    const auto& stShape = context->GetInputShape(1)->GetStorageShape();
    const auto& szShape = context->GetInputShape(2)->GetStorageShape();
    const auto& spShape = context->GetInputShape(3)->GetStorageShape();
    const auto& yShape = context->GetOutputShape(0)->GetStorageShape();
    const bool rank4Ok = (xShape.GetDimNum() == 4U) && (yShape.GetDimNum() == 4U);
    const bool rank2Ok = (stShape.GetDimNum() == 2U) && (szShape.GetDimNum() == 2U) && (spShape.GetDimNum() == 2U);
    if (!rank4Ok || !rank2Ok) {
        return false;
    }
    const int64_t b = xShape.GetDim(0);
    const bool stOk = (stShape.GetDim(0) == b) && (stShape.GetDim(1) == 3);
    const bool szOk = (szShape.GetDim(0) == b) && (szShape.GetDim(1) == 3);
    const bool spOk = (spShape.GetDim(0) == b) && (spShape.GetDim(1) == 3) && (yShape.GetDim(0) == b);
    if (!stOk || !szOk || !spOk) {
        return false;
    }
    out.b = b;
    out.d1 = xShape.GetDim(1);
    out.d2 = xShape.GetDim(2);
    out.d3 = xShape.GetDim(3);
    return true;
}

static bool ReadAttrsAndDtype(gert::TilingContext* context, ParsedTilingInputs& out)
{
    const auto& yShape = context->GetOutputShape(0)->GetStorageShape();
    const int64_t* padMode = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const float* padValue = context->GetAttrs()->GetAttrPointer<float>(1);
    const int64_t* s1 = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t* s2 = context->GetAttrs()->GetAttrPointer<int64_t>(3);
    const int64_t* s3 = context->GetAttrs()->GetAttrPointer<int64_t>(4);
    const bool nullPad = (padMode == nullptr) || (padValue == nullptr);
    const bool nullSz = (s1 == nullptr) || (s2 == nullptr) || (s3 == nullptr);
    if (nullPad || nullSz) {
        return false;
    }
    const bool matchY = (yShape.GetDim(1) == *s1) && (yShape.GetDim(2) == *s2) && (yShape.GetDim(3) == *s3);
    const ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    const bool dtOk = (dt == ge::DT_FLOAT) || (dt == ge::DT_FLOAT16);
    if (!matchY || !dtOk) {
        return false;
    }
    out.padMode = *padMode;
    out.padValue = *padValue;
    out.s1 = *s1;
    out.s2 = *s2;
    out.s3 = *s3;
    out.isF16 = (dt == ge::DT_FLOAT16);
    return true;
}

static void CopyPlanToTilingData(const BodySliceExtractTiling& plan, BodySliceExtractTilingData& data)
{
    data.set_kind(plan.kind);
    data.set_flags(plan.flags);
    data.set_padU32(plan.padU32);
    data.set_a0(plan.a0);
    data.set_a1(plan.a1);
    data.set_a2(plan.a2);
    data.set_a3(plan.a3);
    data.set_b(plan.b);
    data.set_d1(plan.d1);
    data.set_d2(plan.d2);
    data.set_d3(plan.d3);
    data.set_s1(plan.s1);
    data.set_s2(plan.s2);
    data.set_s3(plan.s3);
}

static ge::graphStatus TileBodySliceExtract(gert::TilingContext* context)
{
    ParsedTilingInputs inp{};
    if (!HasRequiredPointers(context) || !ValidateShapes(context, inp) || !ReadAttrsAndDtype(context, inp)) {
        return ge::GRAPH_FAILED;
    }
    uint32_t aivCores = 40U;
    size_t sysWorkspace = 0U;
    if (context->GetPlatformInfo() != nullptr) {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        aivCores = platform.GetCoreNumAiv();
        sysWorkspace = platform.GetLibApiWorkSpaceSize();
    }
    BodySliceExtractTiling plan{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = body_slice_host_plan::kTilingKeyAiv;
    if (!body_slice_host_plan::BuildPlan(inp.b, inp.d1, inp.d2, inp.d3, inp.s1, inp.s2, inp.s3,
                                         inp.isF16, inp.padMode, inp.padValue, true,
                                         static_cast<int64_t>(aivCores), plan, blockDim, tilingKey)) {
        return ge::GRAPH_FAILED;
    }
    BodySliceExtractTilingData data;
    CopyPlanToTilingData(plan, data);

    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = (tilingKey == body_slice_host_plan::kTilingKeyMix) ? sysWorkspace : 0U;
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

#define BODY_SLICE_EXTRACT_OPP
#include "body_slice_extract_def.h"
