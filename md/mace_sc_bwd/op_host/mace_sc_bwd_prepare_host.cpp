/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdint>
#include <limits>

#include "../../common/mace_off_host_utils.h"
#include "mace_sc_bwd_prepare_tiling.h"
#include "mace_sc_bwd_stage_utils.h"

namespace
{
constexpr int64_t kD = 16;
constexpr int64_t kK1 = 23;
constexpr int64_t kK2 = 4;
constexpr int64_t kC = 96;
constexpr int64_t kMaxNodes = 500000;

int64_t PadTable(int64_t size) { return std::max<int64_t>(8, (size + 7) / 8 * 8); }

bool ValidateNaturalShapes(gert::TilingContext* context, int64_t& n)
{
    if (!mace_sc_bwd_host::HasInputShapes(context, 9U)) return false;
    const auto& x = context->GetInputShape(0)->GetStorageShape();
    const auto& z1 = context->GetInputShape(1)->GetStorageShape();
    const auto& z2 = context->GetInputShape(2)->GetStorageShape();
    if (x.GetDimNum() != 3U || x.GetDim(1) != kC || x.GetDim(2) != kD || z1.GetDimNum() != 3U || z1.GetDim(1) != kK1 ||
        z1.GetDim(2) != kC || z2.GetDimNum() != 3U || z2.GetDim(1) != kK2 || z2.GetDim(2) != kC)
    {
        return false;
    }
    n = x.GetDim(0);
    return n > 0 && n <= kMaxNodes && z1.GetDim(0) == n && z2.GetDim(0) == n;
}

bool Validate(gert::TilingContext* context, int64_t& n, int64_t& p, int64_t& p2)
{
    return ValidateNaturalShapes(context, n) && mace_sc_bwd_host::ReadTableSizes(context, 3U, 6U, p, p2, false);
}

bool CheckInferPointers(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(3) == nullptr ||
        context->GetInputShape(6) == nullptr)
    {
        return false;
    }
    for (size_t i = 0; i < 9U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr) return false;
    }
    return true;
}

bool ValidateInferShapes(gert::InferShapeContext* context)
{
    const auto& x = *context->GetInputShape(0);
    const auto& tabJ = *context->GetInputShape(3);
    const auto& tab2K = *context->GetInputShape(6);
    return x.GetDimNum() == 3U && x.GetDim(0) > 0 && x.GetDim(1) == kC && x.GetDim(2) == kD && tabJ.GetDimNum() == 1U &&
           tab2K.GetDimNum() == 1U;
}

bool ReadInferDimensions(gert::InferShapeContext* context, int64_t& n, int64_t& m, int64_t& p, int64_t& p2)
{
    n = context->GetInputShape(0)->GetDim(0);
    // CWE-190 fix: reject row counts whose flattened dimension would overflow int64_t.
    if (n > std::numeric_limits<int64_t>::max() / kC) return false;
    m = n * kC;
    p = context->GetInputShape(3)->GetDim(0);
    p2 = context->GetInputShape(6)->GetDim(0);
    // CWE-190 fix: PadTable adds 7 before rounding, so reject negative and unrepresentable sizes.
    return p >= 0 && p2 >= 0 && p <= std::numeric_limits<int64_t>::max() - 7 &&
           p2 <= std::numeric_limits<int64_t>::max() - 7;
}

void SetInferOutputs(gert::InferShapeContext* context, int64_t m, int64_t p, int64_t p2)
{
    *context->GetOutputShape(0) = gert::Shape({kD, m});
    *context->GetOutputShape(1) = gert::Shape({kK1, m});
    *context->GetOutputShape(2) = gert::Shape({kK2, m});
    for (size_t i = 3; i < 6U; ++i) *context->GetOutputShape(i) = gert::Shape({PadTable(p)});
    for (size_t i = 6; i < 9U; ++i) *context->GetOutputShape(i) = gert::Shape({PadTable(p2)});
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScBwdPrepareTiling(gert::TilingContext* context)
{
    int64_t n = 0, p = 0, p2 = 0;
    if (!Validate(context, n, p, p2)) return ge::GRAPH_FAILED;
    const uint32_t blockNum =
        mace_off_host::SelectBlockDim(static_cast<uint32_t>(n), mace_off_host::GetVectorCoreCount(context));
    MaceScBwdPrepareTilingData tiling;
    tiling.set_blockNum(blockNum);
    tiling.set_nTotal(static_cast<uint32_t>(n));
    tiling.set_mTotal(static_cast<uint32_t>(n) * 96U);
    tiling.set_pSize(static_cast<uint32_t>(p));
    tiling.set_pPad(static_cast<uint32_t>(PadTable(p)));
    tiling.set_p2Size(static_cast<uint32_t>(p2));
    tiling.set_p2Pad(static_cast<uint32_t>(PadTable(p2)));
    context->SetBlockDim(blockNum);
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScBwdPrepareShape(gert::InferShapeContext* context)
{
    if (!CheckInferPointers(context) || !ValidateInferShapes(context)) return GRAPH_FAILED;
    int64_t n = 0, m = 0, p = 0, p2 = 0;
    if (!ReadInferDimensions(context, n, m, p, p2)) return GRAPH_FAILED;
    SetInferOutputs(context, m, p, p2);
    return GRAPH_SUCCESS;
}

graphStatus InferMaceScBwdPrepareDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
    {
        if (context->SetOutputDataType(i, DT_FLOAT) != GRAPH_SUCCESS) return GRAPH_FAILED;
    }
    for (size_t i : {3U, 4U, 6U, 7U})
    {
        if (context->SetOutputDataType(i, DT_INT32) != GRAPH_SUCCESS) return GRAPH_FAILED;
    }
    for (size_t i : {5U, 8U})
    {
        if (context->SetOutputDataType(i, DT_FLOAT) != GRAPH_SUCCESS) return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
}  // namespace ge
