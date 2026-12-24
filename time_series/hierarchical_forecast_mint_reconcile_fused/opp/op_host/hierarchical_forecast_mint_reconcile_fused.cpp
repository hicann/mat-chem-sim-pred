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
#include "hierarchical_forecast_mint_reconcile_fused_tiling.h"

namespace {
struct Params {
    int64_t batch_size;
    int64_t n_total;
    int64_t m_bottom;
    int64_t pg_iters;
    float reg_eps;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    if (!timeseries_host::ReadIntAttr(attrs, 0, 1, 16384, p.batch_size) ||
        !timeseries_host::ReadIntAttr(attrs, 1, 1, 24, p.n_total) ||
        !timeseries_host::ReadIntAttr(attrs, 2, 1, 16, p.m_bottom) ||
        !timeseries_host::ReadIntAttr(attrs, 3, 0, 64, p.pg_iters)) {
        return false;
    }
    const auto* reg_eps = attrs->GetAttrPointer<float>(4);
    if (reg_eps == nullptr || !std::isfinite(*reg_eps) || *reg_eps < 1.0e-12f) {
        return false;
    }
    p.reg_eps = *reg_eps;
    return p.n_total >= p.m_bottom;
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.batch_size, p.n_total}) &&
           timeseries_host::OutputShape(context, 1, {p.batch_size, p.m_bottom}) &&
           timeseries_host::OutputShape(context, 2, {p.batch_size});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.batch_size, p.n_total}) ||
        !Matches(context->GetInputShape(1), {p.batch_size, p.n_total}) ||
        !Matches(context->GetInputShape(2), {p.n_total, p.m_bottom}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    HierarchicalForecastMintReconcileFusedTilingData data;
    data.set_batch_size(static_cast<uint32_t>(p.batch_size));
    data.set_n_total(static_cast<uint32_t>(p.n_total));
    data.set_m_bottom(static_cast<uint32_t>(p.m_bottom));
    data.set_pg_iters(static_cast<uint32_t>(p.pg_iters));
    data.set_reg_eps(static_cast<float>(p.reg_eps));
    const auto work = static_cast<uint32_t>((p.batch_size + 15) / 16);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
class HierarchicalForecastMintReconcileFused : public OpDef {
public:
    explicit HierarchicalForecastMintReconcileFused(const char* name) : OpDef(name)
    {
        this->Input("yHat").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("wInv").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("sumMat").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("yRecOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("bBottomOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("wlsLossOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("batch_size").AttrType(REQUIRED).Int();
        this->Attr("n_total").AttrType(REQUIRED).Int();
        this->Attr("m_bottom").AttrType(REQUIRED).Int();
        this->Attr("pg_iters").AttrType(REQUIRED).Int();
        this->Attr("reg_eps").AttrType(REQUIRED).Float();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(timeseries_host::InferFloatTypes<3, 3>);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910_93").AddConfig("ascend910b");
    }
};

OP_ADD(HierarchicalForecastMintReconcileFused);

}  // namespace ops
