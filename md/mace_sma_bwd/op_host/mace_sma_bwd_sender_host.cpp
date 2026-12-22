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
#include "mace_sma_bwd_sender_tiling.h"

namespace
{
constexpr uint32_t kNumU = 96U, kMaxNodes = 500000U;
bool Validate(gert::TilingContext* context, uint32_t& n, uint32_t& e)
{
    if (context == nullptr) return false;
    for (size_t i = 0; i < 3U; ++i)
    {
        if (context->GetInputShape(i) == nullptr) return false;
    }
    const auto& gxe = context->GetInputShape(0)->GetStorageShape();
    const auto& offsets = context->GetInputShape(1)->GetStorageShape();
    const auto& sndE = context->GetInputShape(2)->GetStorageShape();
    if (gxe.GetDimNum() != 2U || gxe.GetDim(1) != kNumU || offsets.GetDimNum() != 1U || offsets.GetDim(0) < 1 ||
        sndE.GetDimNum() != 1U || sndE.GetDim(0) != gxe.GetDim(0))
        return false;
    const int64_t n64 = offsets.GetDim(0) - 1;
    const int64_t e64 = gxe.GetDim(0);
    if (n64 < 0 || n64 > kMaxNodes || e64 < 0 || e64 > INT32_MAX) return false;
    const auto* output = context->GetOutputShape(0);
    if (output == nullptr) return false;
    const auto& outShape = output->GetStorageShape();
    if (outShape.GetDimNum() != 2U || outShape.GetDim(0) != n64 || outShape.GetDim(1) != kNumU) return false;
    n = static_cast<uint32_t>(n64);
    e = static_cast<uint32_t>(e64);
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceSmaBwdSenderTiling(gert::TilingContext* context)
{
    uint32_t n = 0, e = 0;
    if (!Validate(context, n, e)) return ge::GRAPH_FAILED;
    const uint32_t blockNum = mace_off_host::SelectBlockDim(n, mace_off_host::GetVectorCoreCount(context));
    MaceSmaBwdSenderTilingData tiling;
    tiling.set_blockNum(blockNum);
    tiling.set_nTotal(n);
    tiling.set_eTotal(e);
    context->SetBlockDim(blockNum);
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceSmaBwdSenderShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetOutputShape(0) == nullptr)
        return GRAPH_FAILED;
    const auto& gxe = *context->GetInputShape(0);
    const auto& offsets = *context->GetInputShape(1);
    // CWE-20 fix: validate both source ranks before copying metadata and calling SetDim.
    if (gxe.GetDimNum() != 2U || gxe.GetDim(1) != kNumU || offsets.GetDimNum() != 1U || offsets.GetDim(0) < 1)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = gxe;
    context->GetOutputShape(0)->SetDim(0, offsets.GetDim(0) - 1);
    context->GetOutputShape(0)->SetDim(1, kNumU);
    return GRAPH_SUCCESS;
}
graphStatus InferMaceSmaBwdSenderDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge
