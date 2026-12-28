/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_tiling.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(RadialBasisBatchTilingData)
    TILING_DATA_FIELD_DEF(int64_t, totalSlots);
    TILING_DATA_FIELD_DEF(int64_t, slotAlign);
    TILING_DATA_FIELD_DEF(int32_t, dtype);
    TILING_DATA_FIELD_DEF(uint32_t, uNb);
    TILING_DATA_FIELD_DEF(int32_t, pOrder);
    TILING_DATA_FIELD_DEF(uint32_t, launchBlks);
    TILING_DATA_FIELD_DEF(float, r_c);
    TILING_DATA_FIELD_DEF(float, r_min);
    TILING_DATA_FIELD_DEF(float, negSpInvRc);
    TILING_DATA_FIELD_DEF(float, invSpan);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RadialBasisBatch, RadialBasisBatchTilingData)

static bool ValidateAndParseRbfContext(gert::TilingContext* context, rbf_tiling::Params& params)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr || context->GetInputDesc(0) == nullptr ||
        context->GetAttrs() == nullptr) {
        return false;
    }
    const auto& dShape = context->GetInputShape(0)->GetStorageShape();
    const auto& iShape = context->GetInputShape(1)->GetStorageShape();
    if (dShape.GetDimNum() != 3 || iShape.GetDimNum() != 3 ||
        dShape.GetDim(0) != iShape.GetDim(0) || dShape.GetDim(1) != iShape.GetDim(1) ||
        dShape.GetDim(2) != iShape.GetDim(2)) {
        return false;
    }
    const ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16) {
        return false;
    }
    const auto* attrs = context->GetAttrs();
    const float rc = attrs->GetAttrPointer<float>(0) ? *attrs->GetAttrPointer<float>(0) : rbf_tiling::kDefaultRc;
    const float rmin = attrs->GetAttrPointer<float>(1) ? *attrs->GetAttrPointer<float>(1) : rbf_tiling::kDefaultRmin;
    const int64_t nb = attrs->GetAttrPointer<int64_t>(2) ? *attrs->GetAttrPointer<int64_t>(2) : rbf_tiling::kDefaultNb;
    const int64_t p = attrs->GetAttrPointer<int64_t>(3) ? *attrs->GetAttrPointer<int64_t>(3) : rbf_tiling::kDefaultP;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    return rbf_tiling::ValidateAndCompute(
        dShape.GetDim(0), dShape.GetDim(1), dShape.GetDim(2), (dt == ge::DT_FLOAT16) ? 1 : 0,
        rc, rmin, nb, p, static_cast<int64_t>(platform.GetCoreNumAiv()), params);
}

static ge::graphStatus TilingRadialBasisBatch(gert::TilingContext* context)
{
    rbf_tiling::Params params;
    if (!ValidateAndParseRbfContext(context, params)) {
        return ge::GRAPH_FAILED;
    }
    RadialBasisBatchTilingData tiling;
    tiling.set_totalSlots(params.totalSlots);
    tiling.set_slotAlign(params.slotAlign);
    tiling.set_dtype(params.dtype);
    tiling.set_uNb(params.uNb);
    tiling.set_pOrder(params.pOrder);
    tiling.set_launchBlks(params.blockDim);
    tiling.set_r_c(params.rc);
    tiling.set_r_min(params.rmin);
    tiling.set_negSpInvRc(params.negSpInvRc);
    tiling.set_invSpan(params.invSpan);
    auto* ws = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (ws == nullptr || raw == nullptr || raw->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    context->SetBlockDim(params.blockDim);
    tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferRadialBasisBatchShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetAttrs() == nullptr) {
        return GRAPH_FAILED;
    }
    const auto* dShape = context->GetInputShape(0);
    if (dShape->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    const auto* nbPtr = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t nb = (nbPtr != nullptr) ? *nbPtr : rbf_tiling::kDefaultNb;
    auto* out = context->GetOutputShape(0);
    if (nb < 1 || nb > 16 || out == nullptr) {
        return GRAPH_FAILED;
    }
    out->SetDimNum(4);
    out->SetDim(0, dShape->GetDim(0));
    out->SetDim(1, dShape->GetDim(1));
    out->SetDim(2, dShape->GetDim(2));
    out->SetDim(3, nb);
    return GRAPH_SUCCESS;
}

static graphStatus InferRadialBasisBatchDataType(gert::InferDataTypeContext* context)
{
    return (context != nullptr) ? context->SetOutputDataType(0, context->GetInputDataType(0)) : GRAPH_FAILED;
}

}  // namespace ge

#define RBF_OPP_BUILD
#include "radial_basis_batch_def.h"
