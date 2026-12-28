/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_list_pbc_fixed_k_tiling.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(NeighborListPbcFixedKTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, b);
    TILING_DATA_FIELD_DEF(uint32_t, n);
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);
    TILING_DATA_FIELD_DEF(float, rCut);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NeighborListPbcFixedK, NeighborListPbcFixedKTilingData)

static ge::graphStatus TilingNl(gert::TilingContext* context)
{
    if (!context || !context->GetInputShape(0) || !context->GetInputShape(1) || !context->GetAttrs()) {
        return ge::GRAPH_FAILED;
    }
    const auto& pS = context->GetInputShape(0)->GetStorageShape();
    const auto& bS = context->GetInputShape(1)->GetStorageShape();
    if (pS.GetDimNum() != 3 || bS.GetDimNum() != 3) return ge::GRAPH_FAILED;
    const auto* rPtr = context->GetAttrs()->GetAttrPointer<float>(0);
    const auto* kPtr = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const float rCut = (rPtr != nullptr) ? *rPtr : nl_tiling::kDefaultRCut;
    const int64_t k = (kPtr != nullptr) ? *kPtr : nl_tiling::kDefaultK;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cores = static_cast<int64_t>(platform.GetCoreNumAiv());
    nl_tiling::Params p;
    if (!nl_tiling::ValidateAndCompute(
            pS.GetDim(0), pS.GetDim(1), pS.GetDim(2),
            bS.GetDim(0), bS.GetDim(1), bS.GetDim(2), rCut, k, cores, p)) {
        return ge::GRAPH_FAILED;
    }
    NeighborListPbcFixedKTilingData td;
    td.set_b(p.b);
    td.set_n(p.n);
    td.set_k(p.k);
    td.set_blockNum(p.blockDim);
    td.set_rCut(p.rCut);
    auto* ws = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (!ws || !raw || raw->GetCapacity() < td.GetDataSize()) return ge::GRAPH_FAILED;
    ws[0] = 0;
    context->SetBlockDim(p.blockDim);
    td.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(td.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferNlShape(gert::InferShapeContext* context)
{
    if (!context || !context->GetInputShape(0) || !context->GetAttrs()) return GRAPH_FAILED;
    const auto* pS = context->GetInputShape(0);
    const auto* kPtr = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const int64_t k = (kPtr != nullptr) ? *kPtr : nl_tiling::kDefaultK;
    if (pS->GetDimNum() != 3 || k < 1 || k > nl_tiling::kMaxK) return GRAPH_FAILED;
    auto* iS = context->GetOutputShape(0);
    auto* dS = context->GetOutputShape(1);
    auto* nS = context->GetOutputShape(2);
    if (!iS || !dS || !nS) return GRAPH_FAILED;
    iS->SetDimNum(3); iS->SetDim(0, pS->GetDim(0)); iS->SetDim(1, pS->GetDim(1)); iS->SetDim(2, k);
    dS->SetDimNum(3); dS->SetDim(0, pS->GetDim(0)); dS->SetDim(1, pS->GetDim(1)); dS->SetDim(2, k);
    nS->SetDimNum(2); nS->SetDim(0, pS->GetDim(0)); nS->SetDim(1, pS->GetDim(1));
    return GRAPH_SUCCESS;
}

static graphStatus InferNlDataType(gert::InferDataTypeContext* context)
{
    if (!context) return GRAPH_FAILED;
    if (context->SetOutputDataType(0, DT_INT32) != GRAPH_SUCCESS ||
        context->SetOutputDataType(1, DT_FLOAT) != GRAPH_SUCCESS ||
        context->SetOutputDataType(2, DT_INT32) != GRAPH_SUCCESS) return GRAPH_FAILED;
    return GRAPH_SUCCESS;
}

}  // namespace ge

#define NL_OPP_BUILD
#include "neighbor_list_pbc_fixed_k_def.h"
