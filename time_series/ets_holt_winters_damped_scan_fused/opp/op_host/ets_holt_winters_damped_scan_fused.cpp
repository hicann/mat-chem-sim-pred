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
#include "../../../common/opp_forecast_utils.h"
#include "ets_holt_winters_damped_scan_fused_tiling.h"

namespace {
struct Params {
    int64_t seq_len;
    int64_t num_series;
    int64_t season_len;
    int64_t horizon;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    return timeseries_host::ReadIntAttr(attrs, 0, 1, 2048, p.seq_len) &&
           timeseries_host::ReadIntAttr(attrs, 1, 1, 65536, p.num_series) &&
           timeseries_host::ReadIntAttr(attrs, 2, 2, 32, p.season_len) &&
           timeseries_host::ReadIntAttr(attrs, 3, 1, 192, p.horizon);
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.seq_len, p.num_series}) &&
           timeseries_host::OutputShape(context, 1, {p.horizon, p.num_series}) &&
           timeseries_host::OutputShape(context, 2, {p.num_series});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.seq_len, p.num_series}) ||
        !Matches(context->GetInputShape(1), {p.num_series}) ||
        !Matches(context->GetInputShape(2), {p.num_series}) ||
        !Matches(context->GetInputShape(3), {p.season_len, p.num_series}) ||
        !Matches(context->GetInputShape(4), {p.num_series}) ||
        !Matches(context->GetInputShape(5), {p.num_series}) ||
        !Matches(context->GetInputShape(6), {p.num_series}) ||
        !Matches(context->GetInputShape(7), {p.num_series}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    EtsHoltWintersDampedScanFusedTilingData data;
    data.set_seq_len(static_cast<uint32_t>(p.seq_len));
    data.set_num_series(static_cast<uint32_t>(p.num_series));
    data.set_season_len(static_cast<uint32_t>(p.season_len));
    data.set_horizon(static_cast<uint32_t>(p.horizon));
    const auto work = static_cast<uint32_t>((p.num_series + 63) / 64);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
class EtsHoltWintersDampedScanFused : public OpDef {
public:
    explicit EtsHoltWintersDampedScanFused(const char* name) : OpDef(name)
    {
        this->Input("seriesY").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("initLevel").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("initTrend").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("initSeason").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("alphaParam").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("betaParam").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("gammaParam").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("phiParam").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("fittedOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("forecastOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("sseOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("seq_len").AttrType(REQUIRED).Int();
        this->Attr("num_series").AttrType(REQUIRED).Int();
        this->Attr("season_len").AttrType(REQUIRED).Int();
        this->Attr("horizon").AttrType(REQUIRED).Int();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(timeseries_host::InferFloatTypes<8, 3>);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910_93").AddConfig("ascend910b");
    }
};

OP_ADD(EtsHoltWintersDampedScanFused);

}  // namespace ops
