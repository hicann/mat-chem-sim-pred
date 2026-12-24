/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include "../../common/opp_forecast_utils.h"
#include "moirai2_partial_rotary_qk_fused_opp_tiling.h"

namespace {
struct Params {
    int64_t batch;
    int64_t heads;
    int64_t sequence_length;
    int64_t head_dim;
    int64_t rotary_dim;
    int64_t table_length;
};

bool ReadParams(gert::TilingContext* context, Params& p)
{
    if (context->GetInputShape(0) == nullptr || context->GetInputShape(2) == nullptr) {
        return false;
    }
    const auto& q = context->GetInputShape(0)->GetStorageShape();
    const auto& table = context->GetInputShape(2)->GetStorageShape();
    if (q.GetDimNum() != 4 || table.GetDimNum() != 2) {
        return false;
    }
    p = {q.GetDim(0), q.GetDim(1), q.GetDim(2), q.GetDim(3), table.GetDim(1), table.GetDim(0)};
    return p.batch >= 1 && p.batch <= 65536 && p.heads >= 1 && p.heads <= 256 &&
           p.sequence_length >= 1 && p.sequence_length <= 4096 && p.head_dim >= 8 && p.head_dim <= 256 &&
           p.head_dim % 8 == 0 && p.rotary_dim >= 8 && p.rotary_dim <= p.head_dim && p.rotary_dim % 8 == 0 &&
           p.table_length >= 1 && p.table_length <= 65536 &&
           p.batch * p.heads * p.sequence_length * p.head_dim <= INT32_MAX;
}

} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context, p) ||
        !Matches(context->GetInputShape(0), {p.batch, p.heads, p.sequence_length, p.head_dim}) ||
        !Matches(context->GetInputShape(1), {p.batch, p.heads, p.sequence_length, p.head_dim}) ||
        !Matches(context->GetInputShape(2), {p.table_length, p.rotary_dim}) ||
        !Matches(context->GetInputShape(3), {p.table_length, p.rotary_dim}) ||
        !Matches(context->GetInputShape(4), {p.batch, p.sequence_length}) ||
        !Matches(context->GetOutputShape(0), {p.batch, p.heads, p.sequence_length, p.head_dim}) ||
        !Matches(context->GetOutputShape(1), {p.batch, p.heads, p.sequence_length, p.head_dim})) {
        return ge::GRAPH_FAILED;
    }
    Moirai2PartialRotaryQkFusedTilingData data;
    data.set_batch(static_cast<uint32_t>(p.batch));
    data.set_heads(static_cast<uint32_t>(p.heads));
    data.set_sequence_length(static_cast<uint32_t>(p.sequence_length));
    data.set_head_dim(static_cast<uint32_t>(p.head_dim));
    data.set_rotary_dim(static_cast<uint32_t>(p.rotary_dim));
    data.set_table_length(static_cast<uint32_t>(p.table_length));
    const auto work = static_cast<uint32_t>(p.batch >= 16 ? p.batch : p.batch * p.heads);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    *context->GetOutputShape(1) = *context->GetInputShape(1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr ||
        context->GetInputDataType(0) != ge::DT_FLOAT ||
        context->GetInputDataType(1) != ge::DT_FLOAT ||
        context->GetInputDataType(2) != ge::DT_FLOAT ||
        context->GetInputDataType(3) != ge::DT_FLOAT ||
        context->GetInputDataType(4) != ge::DT_INT64 ||
        context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

class Moirai2PartialRotaryQkFused : public OpDef {
public:
    explicit Moirai2PartialRotaryQkFused(const char* name) : OpDef(name)
    {
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("cosine").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("sine").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("sequence_id").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("query_output").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("key_output").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950pr_9579");
    }
};

OP_ADD(Moirai2PartialRotaryQkFused);

}  // namespace ops
