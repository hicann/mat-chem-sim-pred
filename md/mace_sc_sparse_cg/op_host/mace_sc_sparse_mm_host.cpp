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
#include "mace_sc_sparse_mm_tiling.h"

namespace
{
bool Validate(gert::TilingContext* c, uint32_t& validNodes, uint32_t& mTotal, uint32_t& pPad)
{
    if (c == nullptr) return false;
    for (size_t i = 0; i < 6U; ++i)
        if (c->GetInputShape(i) == nullptr) return false;
    const auto& at = c->GetInputShape(0)->GetStorageShape();
    const auto& xt = c->GetInputShape(1)->GetStorageShape();
    if (at.GetDimNum() != 2U || at.GetDim(0) != 384 || at.GetDim(1) <= 0 || at.GetDim(1) > 49152 ||
        (at.GetDim(1) % 96) != 0 || xt.GetDimNum() != 2U || xt.GetDim(0) != 16 || xt.GetDim(1) <= 0 ||
        xt.GetDim(1) > 48000000)
        return false;
    const int64_t p = c->GetInputShape(2)->GetStorageShape().GetDim(0);
    if (p < 8 || p > 1024 || (p % 8) != 0) return false;
    for (size_t i : {3U, 4U, 5U})
        if (c->GetInputShape(i)->GetStorageShape().GetDim(0) != p) return false;
    validNodes = static_cast<uint32_t>(at.GetDim(1) / 96);
    mTotal = static_cast<uint32_t>(xt.GetDim(1));
    pPad = static_cast<uint32_t>(p);
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScSparseMmTiling(gert::TilingContext* context)
{
    uint32_t validNodes = 0, mTotal = 0, pPad = 0;
    if (!Validate(context, validNodes, mTotal, pPad)) return ge::GRAPH_FAILED;
    MaceScSparseMmTilingData tiling;
    tiling.set_blockNum(mace_off_host::GetVectorCoreCount(context));
    tiling.set_node0(0U);
    tiling.set_validNodes(validNodes);
    tiling.set_mc(validNodes * 96U);
    tiling.set_pad0(0U);
    tiling.set_pad1(0U);
    tiling.set_mTotal(mTotal);
    tiling.set_pPad(pPad);
    tiling.set_vt(768U);
    tiling.set_pad2(0U);
    context->SetBlockDim(mace_off_host::GetVectorCoreCount(context));
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScSparseMmShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    context->GetOutputShape(0)->SetDim(0, 16);
    return GRAPH_SUCCESS;
}
graphStatus InferMaceScSparseMmDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge
