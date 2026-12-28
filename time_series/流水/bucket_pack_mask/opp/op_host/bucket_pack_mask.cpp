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
#include "bucket_pack_mask_tiling.h"

namespace ge
{
static bool HasValidInferShapes(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return false;
    }
    const bool inOk = (context->GetInputShape(0) != nullptr) && (context->GetInputShape(1) != nullptr);
    const bool outLoOk = (context->GetOutputShape(0) != nullptr) && (context->GetOutputShape(1) != nullptr);
    const bool outHiOk = (context->GetOutputShape(2) != nullptr) && (context->GetOutputShape(3) != nullptr);
    return inOk && outLoOk && outHiOk;
}

static ge::graphStatus InferBucketPackMaskShape(gert::InferShapeContext* context)
{
    if (!HasValidInferShapes(context))
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* sShape = context->GetInputShape(0);
    const gert::Shape* oShape = context->GetInputShape(1);
    const int64_t* ng = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t* cap = context->GetAttrs()->GetAttrPointer<int64_t>(3);
    const bool shapesOk = (sShape->GetDimNum() == 2U) && (oShape->GetDimNum() == 1U) && (oShape->GetDim(0) >= 2);
    const bool attrsOk = (ng != nullptr) && (cap != nullptr) && (*ng > 0) && (*cap > 0);
    if (!shapesOk || !attrsOk)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t c = sShape->GetDim(1);
    const int64_t b = oShape->GetDim(0) - 1;
    gert::Shape* outPacked = context->GetOutputShape(0);
    outPacked->SetDimNum(3U);
    outPacked->SetDim(0, *ng);
    outPacked->SetDim(1, *cap);
    outPacked->SetDim(2, c);
    gert::Shape* outMask = context->GetOutputShape(1);
    outMask->SetDimNum(2U);
    outMask->SetDim(0, *ng);
    outMask->SetDim(1, *cap);
    context->GetOutputShape(2)->SetDimNum(1U);
    context->GetOutputShape(2)->SetDim(0, b);
    context->GetOutputShape(3)->SetDimNum(1U);
    context->GetOutputShape(3)->SetDim(0, *ng);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferBucketPackMaskDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dt = context->GetInputDataType(0);
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16)
    {
        return ge::GRAPH_FAILED;
    }
    const bool outOk = (context->SetOutputDataType(0, dt) == ge::GRAPH_SUCCESS) &&
                       (context->SetOutputDataType(1, ge::DT_UINT8) == ge::GRAPH_SUCCESS) &&
                       (context->SetOutputDataType(2, ge::DT_INT32) == ge::GRAPH_SUCCESS) &&
                       (context->SetOutputDataType(3, ge::DT_INT32) == ge::GRAPH_SUCCESS);
    return outOk ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}
}  // namespace ge

namespace optiling
{
BEGIN_TILING_DATA_DEF(BucketPackMaskTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, kind);
    TILING_DATA_FIELD_DEF(uint32_t, pad32);
    TILING_DATA_FIELD_DEF(int32_t, esz);
    TILING_DATA_FIELD_DEF(uint32_t, limU32);
    TILING_DATA_FIELD_DEF(uint64_t, a0);
    TILING_DATA_FIELD_DEF(uint64_t, a1);
    TILING_DATA_FIELD_DEF(int64_t, batch);
    TILING_DATA_FIELD_DEF(int64_t, ncols);
    TILING_DATA_FIELD_DEF(int64_t, ng);
    TILING_DATA_FIELD_DEF(int64_t, cap);
    TILING_DATA_FIELD_DEF(int64_t, workers);
    TILING_DATA_FIELD_DEF(int64_t, edNum);
    TILING_DATA_FIELD_DEF_ARR(int64_t, 64, edLim);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BucketPackMask, BucketPackMaskTilingData)

struct TilingInputs
{
    int64_t nrows;
    int64_t ncols;
    int64_t batch;
    int64_t ng;
    int64_t cap;
    bool isF16;
    const int64_t* bData;
    int64_t bLen;
    float padValue;
};

static bool HasValidTilingContext(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return false;
    }
    const bool inOk = (context->GetInputShape(0) != nullptr) && (context->GetInputShape(1) != nullptr);
    const bool descOk = (context->GetInputDesc(0) != nullptr) && (context->GetOutputShape(0) != nullptr);
    return inOk && descOk;
}

static bool ParseTilingInputs(gert::TilingContext* context, TilingInputs& out)
{
    const auto& sShape = context->GetInputShape(0)->GetStorageShape();
    const auto& oShape = context->GetInputShape(1)->GetStorageShape();
    const auto& pShape = context->GetOutputShape(0)->GetStorageShape();
    if (sShape.GetDimNum() != 2U || oShape.GetDimNum() != 1U || pShape.GetDimNum() != 3U)
    {
        return false;
    }
    const auto* bVec = context->GetAttrs()->GetListInt(0);
    const float* padValue = context->GetAttrs()->GetAttrPointer<float>(1);
    const int64_t* ng = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t* cap = context->GetAttrs()->GetAttrPointer<int64_t>(3);
    const bool ptrOk = (bVec != nullptr) && (padValue != nullptr) && (ng != nullptr) && (cap != nullptr);
    if (!ptrOk || bVec->GetSize() == 0U || bVec->GetSize() > 64U)
    {
        return false;
    }
    const bool outMatch = (pShape.GetDim(0) == *ng) && (pShape.GetDim(1) == *cap) &&
                          (pShape.GetDim(2) == sShape.GetDim(1));
    const ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    const bool dtOk = (dt == ge::DT_FLOAT) || (dt == ge::DT_FLOAT16);
    if (!outMatch || !dtOk)
    {
        return false;
    }
    out.nrows = sShape.GetDim(0);
    out.ncols = sShape.GetDim(1);
    out.batch = oShape.GetDim(0) - 1;
    out.ng = *ng;
    out.cap = *cap;
    out.isF16 = (dt == ge::DT_FLOAT16);
    out.bData = reinterpret_cast<const int64_t*>(bVec->GetData());
    out.bLen = static_cast<int64_t>(bVec->GetSize());
    out.padValue = *padValue;
    return true;
}

static void FillTilingData(const BucketPackMaskTiling& plan, BucketPackMaskTilingData& data)
{
    data.set_kind(plan.kind);
    data.set_pad32(plan.pad32);
    data.set_esz(plan.esz);
    data.set_limU32(plan.limU32);
    data.set_a0(plan.a0);
    data.set_a1(plan.a1);
    data.set_batch(plan.batch);
    data.set_ncols(plan.ncols);
    data.set_ng(plan.ng);
    data.set_cap(plan.cap);
    data.set_workers(plan.workers);
    data.set_edNum(plan.edNum);
    data.set_edLim(plan.edLim);
}

static ge::graphStatus TileBucketPackMask(gert::TilingContext* context)
{
    TilingInputs inp{};
    if (!HasValidTilingContext(context) || !ParseTilingInputs(context, inp))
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
    BucketPackMaskTiling plan{};
    uint32_t blockDim = 1U;
    if (!bucket_pack_host_plan::BuildPlan(inp.nrows, inp.ncols, inp.batch, inp.ng, inp.cap, inp.isF16,
                                          inp.bData, inp.bLen, inp.padValue,
                                          static_cast<int64_t>(aivCores), plan, blockDim))
    {
        return ge::GRAPH_FAILED;
    }
    BucketPackMaskTilingData data;
    FillTilingData(plan, data);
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
}  // namespace optiling

#define BUCKET_PACK_MASK_OPP
#include "bucket_pack_mask_def.h"
