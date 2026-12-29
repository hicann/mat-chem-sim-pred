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
#include <initializer_list>

#include "bucket_pack_mask_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(BucketPackMaskTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, groups);
TILING_DATA_FIELD_DEF(uint32_t, cap);
TILING_DATA_FIELD_DEF(uint32_t, buckets);
TILING_DATA_FIELD_DEF(uint32_t, isHalf);
TILING_DATA_FIELD_DEF(uint32_t, padBits);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BucketPackMask, BucketPackMaskTilingData)

namespace
{

bool SetShape(gert::Shape* out, std::initializer_list<int64_t> dims)
{
    if (out == nullptr)
    {
        return false;
    }
    out->SetDimNum(dims.size());
    size_t idx = 0U;
    for (int64_t dim : dims)
    {
        out->SetDim(idx++, dim);
    }
    return true;
}

bool MatchesShape(const gert::StorageShape* shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr)
    {
        return false;
    }
    const auto& storage = shape->GetStorageShape();
    if (storage.GetDimNum() != dims.size())
    {
        return false;
    }
    size_t idx = 0U;
    for (int64_t dim : dims)
    {
        if (storage.GetDim(idx++) != dim)
        {
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto* seqsShape = ctx->GetInputShape(0);
    const auto* offShape = ctx->GetInputShape(1);
    const auto* bndShape = ctx->GetInputShape(2);
    if (seqsShape == nullptr || offShape == nullptr || bndShape == nullptr || seqsShape->GetDimNum() != 2U ||
        offShape->GetDimNum() != 1U || bndShape->GetDimNum() != 1U)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = offShape->GetDim(0) - 1;
    const int64_t channels = seqsShape->GetDim(1);
    if (batch < 0 || channels < 0)
    {
        return ge::GRAPH_FAILED;
    }
    return (SetShape(ctx->GetOutputShape(0), {-1, -1, channels}) && SetShape(ctx->GetOutputShape(1), {-1, -1}) &&
            SetShape(ctx->GetOutputShape(2), {batch}) && SetShape(ctx->GetOutputShape(3), {-1}))
               ? ge::GRAPH_SUCCESS
               : ge::GRAPH_FAILED;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto seqType = ctx->GetInputDataType(0);
    if ((seqType != ge::DT_FLOAT && seqType != ge::DT_FLOAT16) || ctx->GetInputDataType(1) != ge::DT_INT32 ||
        ctx->GetInputDataType(2) != ge::DT_INT32)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, seqType);
    ctx->SetOutputDataType(1, ge::DT_INT8);
    ctx->SetOutputDataType(2, ge::DT_INT32);
    ctx->SetOutputDataType(3, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t coreNum = bucket_pack_mask::kDefaultMaxCores;
    if (ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aivNum > 0U)
        {
            coreNum = aivNum;
        }
    }
    return coreNum;
}

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx, const bucket_pack_mask::BucketPackMaskTilingPlan& plan)
{
    BucketPackMaskTilingData data;
    data.set_batch(plan.batch);
    data.set_rows(plan.rows);
    data.set_channels(plan.channels);
    data.set_groups(plan.groups);
    data.set_cap(plan.cap);
    data.set_buckets(plan.buckets);
    data.set_isHalf(plan.isHalf);
    data.set_padBits(plan.padBits);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    ctx->SetBlockDim(plan.blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputShape(1) == nullptr ||
        ctx->GetInputShape(2) == nullptr || ctx->GetOutputShape(0) == nullptr || ctx->GetInputDesc(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto& seqsShape = ctx->GetInputShape(0)->GetStorageShape();
    const auto& offShape = ctx->GetInputShape(1)->GetStorageShape();
    const auto& bndShape = ctx->GetInputShape(2)->GetStorageShape();
    const auto& packedShape = ctx->GetOutputShape(0)->GetStorageShape();
    if (seqsShape.GetDimNum() != 2U || offShape.GetDimNum() != 1U || bndShape.GetDimNum() != 1U ||
        packedShape.GetDimNum() != 3U)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = offShape.GetDim(0) - 1;
    const int64_t rows = seqsShape.GetDim(0);
    const int64_t channels = seqsShape.GetDim(1);
    const int64_t groups = packedShape.GetDim(0);
    const int64_t cap = packedShape.GetDim(1);
    if (packedShape.GetDim(2) != channels || !MatchesShape(ctx->GetOutputShape(1), {groups, cap}) ||
        !MatchesShape(ctx->GetOutputShape(2), {batch}) || !MatchesShape(ctx->GetOutputShape(3), {groups}))
    {
        return ge::GRAPH_FAILED;
    }
    const float* padPtr = (ctx->GetAttrs() != nullptr) ? ctx->GetAttrs()->GetAttrPointer<float>(0) : nullptr;
    const float padVal = (padPtr != nullptr) ? *padPtr : 0.0F;
    const bool isHalf = (ctx->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT16);
    bucket_pack_mask::BucketPackMaskTilingPlan plan{};
    if (!bucket_pack_mask::PlanBucketPackMask(batch, rows, channels, groups, cap, bndShape.GetDim(0), isHalf, padVal,
                                              ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define BUCKET_PACK_MASK_OPP
#include "bucket_pack_mask_def.h"
