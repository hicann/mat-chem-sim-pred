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
#include "quantile_huber_monotonic_rearrange_grad_fused_tiling.h"

namespace {
struct Params {
    int64_t num_rows;
    int64_t num_quantiles;
    float huber_kappa;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    if (!timeseries_host::ReadIntAttr(attrs, 0, 1, 262144, p.num_rows) ||
        !timeseries_host::ReadIntAttr(attrs, 1, 2, 32, p.num_quantiles)) {
        return false;
    }
    const auto* huber_kappa = attrs->GetAttrPointer<float>(2);
    if (huber_kappa == nullptr || !std::isfinite(*huber_kappa) || *huber_kappa < 1.0e-6f) {
        return false;
    }
    p.huber_kappa = *huber_kappa;
    return true;
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.num_quantiles, p.num_rows}) &&
           timeseries_host::OutputShape(context, 1, {p.num_quantiles, p.num_rows}) &&
           timeseries_host::OutputShape(context, 2, {p.num_rows});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.num_quantiles, p.num_rows}) ||
        !Matches(context->GetInputShape(1), {p.num_rows}) ||
        !Matches(context->GetInputShape(2), {p.num_quantiles}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    QuantileHuberMonotonicRearrangeGradFusedTilingData data;
    data.set_num_rows(static_cast<uint32_t>(p.num_rows));
    data.set_num_quantiles(static_cast<uint32_t>(p.num_quantiles));
    data.set_huber_kappa(static_cast<float>(p.huber_kappa));
    const auto work = static_cast<uint32_t>((p.num_rows + 127) / 128);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
class QuantileHuberMonotonicRearrangeGradFused : public OpDef {
public:
    explicit QuantileHuberMonotonicRearrangeGradFused(const char* name) : OpDef(name)
    {
        this->Input("rawQuantiles").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("targets").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("quantileLevels").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("rearrangedOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("gradRawOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("rowLossOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("num_rows").AttrType(REQUIRED).Int();
        this->Attr("num_quantiles").AttrType(REQUIRED).Int();
        this->Attr("huber_kappa").AttrType(REQUIRED).Float();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(timeseries_host::InferFloatTypes<3, 3>);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910_93").AddConfig("ascend910b");
    }
};

OP_ADD(QuantileHuberMonotonicRearrangeGradFused);

}  // namespace ops
