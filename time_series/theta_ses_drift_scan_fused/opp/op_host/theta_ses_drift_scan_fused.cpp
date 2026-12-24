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
#include "theta_ses_drift_scan_fused_tiling.h"

namespace {
struct Params {
    int64_t seq_len;
    int64_t channels;
    int64_t horizon;
    float phi_damp;
    float theta_weight;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    if (!timeseries_host::ReadIntAttr(attrs, 0, 1, 4096, p.seq_len) ||
        !timeseries_host::ReadIntAttr(attrs, 1, 1, 32768, p.channels) ||
        !timeseries_host::ReadIntAttr(attrs, 2, 1, 256, p.horizon)) {
        return false;
    }
    const auto* phi_damp = attrs->GetAttrPointer<float>(3);
    if (phi_damp == nullptr || !std::isfinite(*phi_damp) || *phi_damp > 1.0f) {
        return false;
    }
    p.phi_damp = *phi_damp;
    const auto* theta_weight = attrs->GetAttrPointer<float>(4);
    if (theta_weight == nullptr || !std::isfinite(*theta_weight) || *theta_weight < 0.0f || *theta_weight > 2.0f) {
        return false;
    }
    p.theta_weight = *theta_weight;
    return p.phi_damp > 0.0f;
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.seq_len, p.channels}) &&
           timeseries_host::OutputShape(context, 1, {p.horizon, p.channels}) &&
           timeseries_host::OutputShape(context, 2, {p.channels});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.seq_len, p.channels}) ||
        !Matches(context->GetInputShape(1), {p.channels}) ||
        !Matches(context->GetInputShape(2), {p.channels}) ||
        !Matches(context->GetInputShape(3), {p.channels}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    ThetaSesDriftScanFusedTilingData data;
    data.set_seq_len(static_cast<uint32_t>(p.seq_len));
    data.set_channels(static_cast<uint32_t>(p.channels));
    data.set_horizon(static_cast<uint32_t>(p.horizon));
    data.set_phi_damp(static_cast<float>(p.phi_damp));
    data.set_theta_weight(static_cast<float>(p.theta_weight));
    data.set_inv_seq_len(static_cast<float>(1.0f / static_cast<float>(p.seq_len)));
    const auto work = static_cast<uint32_t>((p.channels + 63) / 64);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
class ThetaSesDriftScanFused : public OpDef {
public:
    explicit ThetaSesDriftScanFused(const char* name) : OpDef(name)
    {
        this->Input("ySeq").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("lInit").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("alpha").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("driftSlope").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("fittedOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("forecastOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("mseOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("seq_len").AttrType(REQUIRED).Int();
        this->Attr("channels").AttrType(REQUIRED).Int();
        this->Attr("horizon").AttrType(REQUIRED).Int();
        this->Attr("phi_damp").AttrType(REQUIRED).Float();
        this->Attr("theta_weight").AttrType(REQUIRED).Float();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(timeseries_host::InferFloatTypes<4, 3>);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910_93").AddConfig("ascend910b");
    }
};

OP_ADD(ThetaSesDriftScanFused);

}  // namespace ops
