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

#include "../../common/mace_off_host_utils.h"
#include "mace_sc_tail2_tiling.h"

namespace
{
bool ValidateTileShapes(const gert::Shape& out2, const gert::Shape& xt)
{
    return out2.GetDimNum() == 2U && out2.GetDim(0) == 16 && out2.GetDim(1) > 0 && out2.GetDim(1) <= 49152 &&
           (out2.GetDim(1) % 96) == 0 && xt.GetDimNum() == 2U && xt.GetDim(0) == 16 && xt.GetDim(1) > 0 &&
           xt.GetDim(1) <= 48000000;
}

bool ValidateDataShapes(const gert::Shape& x, const gert::Shape& z3, const gert::Shape& u1)
{
    return x.GetDimNum() == 3U && x.GetDim(1) == 96 && x.GetDim(2) == 16 && z3.GetDimNum() == 2U &&
           z3.GetDim(1) == 96 && u1.GetDimNum() == 1U && u1.GetDim(0) == 16;
}

bool Validate(gert::TilingContext* c, uint32_t& validNodes, uint32_t& mTotal)
{
    if (c == nullptr) return false;
    for (size_t i = 0; i < 5U; ++i)
    {
        if (c->GetInputShape(i) == nullptr) return false;
    }
    const auto& out2 = c->GetInputShape(0)->GetStorageShape();
    const auto& xt = c->GetInputShape(1)->GetStorageShape();
    const auto& x = c->GetInputShape(2)->GetStorageShape();
    const auto& z3 = c->GetInputShape(3)->GetStorageShape();
    const auto& u1 = c->GetInputShape(4)->GetStorageShape();
    if (!ValidateTileShapes(out2, xt) || !ValidateDataShapes(x, z3, u1)) return false;
    const int64_t n = x.GetDim(0);
    if (n <= 0 || n > 512 || out2.GetDim(1) != n * 96 || z3.GetDim(0) != n) return false;
    validNodes = static_cast<uint32_t>(n);
    mTotal = static_cast<uint32_t>(xt.GetDim(1));
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScTail2Tiling(gert::TilingContext* context)
{
    uint32_t validNodes = 0, mTotal = 0;
    if (!Validate(context, validNodes, mTotal)) return ge::GRAPH_FAILED;
    MaceScTail2TilingData tiling;
    tiling.set_blockNum(mace_off_host::GetVectorCoreCount(context));
    tiling.set_node0(0U);
    tiling.set_validNodes(validNodes);
    tiling.set_mc(validNodes * 96U);
    tiling.set_pad0(0U);
    tiling.set_pad1(0U);
    tiling.set_mTotal(mTotal);
    tiling.set_pPad(0U);
    tiling.set_vt(768U);
    tiling.set_pad2(0U);
    context->SetBlockDim(mace_off_host::GetVectorCoreCount(context));
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScTail2Shape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(3) == nullptr || context->GetOutputShape(0) == nullptr)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = *context->GetInputShape(3);
    return GRAPH_SUCCESS;
}
graphStatus InferMaceScTail2DataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge
