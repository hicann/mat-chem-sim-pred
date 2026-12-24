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
#include "gated_deltanet_chunk_scan_fused_tiling.h"

namespace {
struct Params {
    int64_t batch_size;
    int64_t num_heads;
    int64_t seq_len;
    int64_t head_dim;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    return timeseries_host::ReadIntAttr(attrs, 0, 1, 256, p.batch_size) &&
           timeseries_host::ReadIntAttr(attrs, 1, 1, 32, p.num_heads) &&
           timeseries_host::ReadIntAttr(attrs, 2, 1, 4096, p.seq_len) &&
           timeseries_host::ReadIntAttr(attrs, 3, 8, 64, p.head_dim) &&
           p.head_dim % 8 == 0;
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.batch_size, p.num_heads, p.seq_len, p.head_dim}) &&
           timeseries_host::OutputShape(context, 1, {p.batch_size, p.num_heads, p.head_dim, p.head_dim});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.batch_size, p.num_heads, p.seq_len, p.head_dim}) ||
        !Matches(context->GetInputShape(1), {p.batch_size, p.num_heads, p.seq_len, p.head_dim}) ||
        !Matches(context->GetInputShape(2), {p.batch_size, p.num_heads, p.seq_len, p.head_dim}) ||
        !Matches(context->GetInputShape(3), {p.batch_size, p.num_heads, p.seq_len}) ||
        !Matches(context->GetInputShape(4), {p.batch_size, p.num_heads, p.seq_len}) ||
        !Matches(context->GetInputShape(5), {p.batch_size, p.num_heads, p.head_dim, p.head_dim}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    GatedDeltanetChunkScanFusedTilingData data;
    data.set_batch_size(static_cast<uint32_t>(p.batch_size));
    data.set_num_heads(static_cast<uint32_t>(p.num_heads));
    data.set_seq_len(static_cast<uint32_t>(p.seq_len));
    data.set_head_dim(static_cast<uint32_t>(p.head_dim));
    data.set_tile_len(static_cast<uint32_t>(32U));
    const auto work = static_cast<uint32_t>(p.batch_size * p.num_heads);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
class GatedDeltanetChunkScanFused : public OpDef {
public:
    explicit GatedDeltanetChunkScanFused(const char* name) : OpDef(name)
    {
        this->Input("q").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("k").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("v").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("alpha").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("initState").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("finalState").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("batch_size").AttrType(REQUIRED).Int();
        this->Attr("num_heads").AttrType(REQUIRED).Int();
        this->Attr("seq_len").AttrType(REQUIRED).Int();
        this->Attr("head_dim").AttrType(REQUIRED).Int();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(timeseries_host::InferFloatTypes<6, 2>);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950pr_9579");
    }
};

OP_ADD(GatedDeltanetChunkScanFused);

}  // namespace ops
