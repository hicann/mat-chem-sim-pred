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
#include "gaussian_mixture_crps_grad_fused_tiling.h"

namespace {
struct Params {
    int64_t batch_size;
    int64_t num_comp;
    float min_std;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    if (!timeseries_host::ReadIntAttr(attrs, 0, 1, 65536, p.batch_size) ||
        !timeseries_host::ReadIntAttr(attrs, 1, 1, 16, p.num_comp)) {
        return false;
    }
    const auto* min_std = attrs->GetAttrPointer<float>(2);
    if (min_std == nullptr || !std::isfinite(*min_std) || *min_std < 1.0e-8f) {
        return false;
    }
    p.min_std = *min_std;
    return true;
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.batch_size}) &&
           timeseries_host::OutputShape(context, 1, {p.batch_size, p.num_comp}) &&
           timeseries_host::OutputShape(context, 2, {p.batch_size, p.num_comp}) &&
           timeseries_host::OutputShape(context, 3, {p.batch_size, p.num_comp});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.batch_size}) ||
        !Matches(context->GetInputShape(1), {p.batch_size, p.num_comp}) ||
        !Matches(context->GetInputShape(2), {p.batch_size, p.num_comp}) ||
        !Matches(context->GetInputShape(3), {p.batch_size, p.num_comp}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    GaussianMixtureCrpsGradFusedTilingData data;
    data.set_batch_size(static_cast<uint32_t>(p.batch_size));
    data.set_num_comp(static_cast<uint32_t>(p.num_comp));
    data.set_min_std(static_cast<float>(p.min_std));
    const auto work = static_cast<uint32_t>((p.batch_size + 63) / 64);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
class GaussianMixtureCrpsGradFused : public OpDef {
public:
    explicit GaussianMixtureCrpsGradFused(const char* name) : OpDef(name)
    {
        this->Input("yTarget").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("means").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("stds").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("crpsOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("gradWeightOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("gradMeanOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("gradStdOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("batch_size").AttrType(REQUIRED).Int();
        this->Attr("num_comp").AttrType(REQUIRED).Int();
        this->Attr("min_std").AttrType(REQUIRED).Float();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(timeseries_host::InferFloatTypes<4, 4>);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910_93").AddConfig("ascend910b");
    }
};

OP_ADD(GaussianMixtureCrpsGradFused);

}  // namespace ops
