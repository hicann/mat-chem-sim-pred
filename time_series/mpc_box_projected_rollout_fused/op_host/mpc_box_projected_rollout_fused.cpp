/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <initializer_list>
#include <limits>
#include "../../common/op_def_utils.h"
#include "../../common/op_host_utils.h"
#include "mpc_box_projected_rollout_fused_tiling.h"
#include "mpc_box_projected_rollout_tiling.h"

namespace optiling {
static bool Matches(const gert::StorageShape* tensor, std::initializer_list<int64_t> dims)
{
    if (tensor == nullptr || tensor->GetStorageShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : dims) {
        if (tensor->GetStorageShape().GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

static bool ValidDimensions(int64_t batch, int64_t horizon, int64_t nx, int64_t nu)
{
    return batch > 0 && batch <= std::numeric_limits<int32_t>::max() && horizon > 0 && horizon <= 32 &&
           nx > 0 && nx <= 8 && nu > 0 && nu <= 4;
}

static bool ValidOptimizer(const int64_t* iters, const float* step)
{
    return iters != nullptr && *iters > 0 && *iters <= kMpcMaxIters &&
           step != nullptr && std::isfinite(*step) && *step > 0.0F;
}

static bool ShapesMatch(gert::TilingContext* context, int64_t b, int64_t h, int64_t nx, int64_t nu)
{
    return Matches(context->GetInputShape(2), {b, nx, nx}) && Matches(context->GetInputShape(3), {b, nx, nu}) &&
           Matches(context->GetInputShape(4), {b, h, nx}) && Matches(context->GetInputShape(5), {nx}) &&
           Matches(context->GetInputShape(6), {nu}) && Matches(context->GetInputShape(7), {nu}) &&
           Matches(context->GetInputShape(8), {nu}) && Matches(context->GetOutputShape(0), {b, h, nu}) &&
           Matches(context->GetOutputShape(1), {b, nu});
}

static ge::graphStatus TilingMpc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& x = context->GetInputShape(0)->GetStorageShape();
    const auto& u = context->GetInputShape(1)->GetStorageShape();
    if (x.GetDimNum() != 2 || u.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t b = x.GetDim(0), nx = x.GetDim(1), h = u.GetDim(1), nu = u.GetDim(2);
    const auto* iters = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto* step = context->GetAttrs()->GetAttrPointer<float>(1);
    if (!ValidDimensions(b, h, nx, nu) || !ValidOptimizer(iters, step) ||
        u.GetDim(0) != b || !ShapesMatch(context, b, h, nx, nu)) {
        return ge::GRAPH_FAILED;
    }
    MpcBoxProjectedRolloutFusedTilingData data;
    data.set_batch(static_cast<uint32_t>(b));
    data.set_horizon(static_cast<uint32_t>(h));
    data.set_nx(static_cast<uint32_t>(nx));
    data.set_nu(static_cast<uint32_t>(nu));
    data.set_num_iters(static_cast<uint32_t>(*iters));
    data.set_step_size(*step);
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    const auto cores = timeseries_host::GetVectorCoreCount(context);
    context->SetBlockDim(timeseries_host::SelectBlockDim(static_cast<uint32_t>(b), cores));
    return timeseries_host::StoreTilingData(context, data);
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferMpcShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(1) == nullptr || context->GetInputShape(1)->GetDimNum() != 3 ||
        context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& controls = *context->GetInputShape(1);
    *context->GetOutputShape(0) = controls;
    auto* cmd = context->GetOutputShape(1);
    cmd->SetDimNum(2);
    cmd->SetDim(0, controls.GetDim(0));
    cmd->SetDim(1, controls.GetDim(2));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferMpcType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 9; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT) {
            return ge::GRAPH_FAILED;
        }
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(1, ge::DT_FLOAT);
}

class MpcBoxProjectedRolloutFused : public TimeSeriesOpDef {
public:
    explicit MpcBoxProjectedRolloutFused(const char* name) : TimeSeriesOpDef(name)
    {
        AddRequiredFloatNdInput("x0");
        AddRequiredFloatNdInput("u_init");
        AddRequiredFloatNdInput("a");
        AddRequiredFloatNdInput("b_mat");
        AddRequiredFloatNdInput("x_ref");
        AddRequiredFloatNdInput("q_diag");
        AddRequiredFloatNdInput("r_diag");
        AddRequiredFloatNdInput("u_min");
        AddRequiredFloatNdInput("u_max");
        AddRequiredFloatNdOutput("u_opt");
        AddRequiredFloatNdOutput("u0_cmd");
        this->Attr("num_iters").AttrType(REQUIRED).Int();
        this->Attr("step_size").AttrType(REQUIRED).Float();
        this->SetInferShape(InferMpcShape).SetInferDataType(InferMpcType);
        this->AICore().SetTiling(optiling::TilingMpc);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(MpcBoxProjectedRolloutFused);
} // namespace ops
