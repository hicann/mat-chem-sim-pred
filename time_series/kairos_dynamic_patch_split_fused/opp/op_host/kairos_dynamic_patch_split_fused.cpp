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
#include "kairos_dynamic_patch_split_fused_opp_tiling.h"

namespace {
struct Params {
    int64_t batch;
    int64_t input_patches;
    int64_t output_patches;
    int64_t patch_size;
    int64_t experts;
};

bool ReadParams(const gert::RuntimeAttrs* attrs, Params& p)
{
    return timeseries_host::ReadPatchCounts(attrs, 512, p) &&
           timeseries_host::ReadIntAttr(attrs, 3, 8, 256, p.patch_size) &&
           timeseries_host::ReadIntAttr(attrs, 4, 1, 8, p.experts) &&
           p.patch_size % 8 == 0;
}

template <typename Context>
bool OutputShapes(Context* context, const Params& p)
{
    return timeseries_host::OutputShape(context, 0, {p.batch, p.output_patches, p.patch_size}) &&
           timeseries_host::OutputShape(context, 1, {p.batch, p.output_patches, p.patch_size}) &&
           timeseries_host::OutputShape(context, 2, {p.batch, p.output_patches}) &&
           timeseries_host::OutputShape(context, 3, {p.batch, p.output_patches, p.experts}) &&
           timeseries_host::OutputShape(context, 4, {p.batch, p.output_patches, p.experts});
}
} // namespace

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    using timeseries_host::Matches;
    Params p{};
    if (context == nullptr || !ReadParams(context->GetAttrs(), p) ||
        !Matches(context->GetInputShape(0), {p.batch, p.input_patches, p.patch_size}) ||
        !Matches(context->GetInputShape(1), {p.batch, p.input_patches, p.patch_size}) ||
        !Matches(context->GetInputShape(2), {p.batch, p.input_patches}) ||
        !Matches(context->GetInputShape(3), {p.batch, p.input_patches, p.experts}) ||
        !Matches(context->GetInputShape(4), {p.batch, p.input_patches, p.experts}) ||
        !Matches(context->GetInputShape(5), {p.batch, p.input_patches}) ||
        !OutputShapes(context, p)) {
        return ge::GRAPH_FAILED;
    }
    KairosDynamicPatchSplitFusedTilingData data;
    data.set_batch(static_cast<uint32_t>(p.batch));
    data.set_input_patches(static_cast<uint32_t>(p.input_patches));
    data.set_output_patches(static_cast<uint32_t>(p.output_patches));
    data.set_patch_size(static_cast<uint32_t>(p.patch_size));
    data.set_experts(static_cast<uint32_t>(p.experts));
    const auto work = static_cast<uint32_t>(p.batch);
    return timeseries_host::FinishForecastTiling(context, data, work);
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr ||
        context->GetInputDataType(0) != ge::DT_FLOAT ||
        context->GetInputDataType(1) != ge::DT_FLOAT ||
        context->GetInputDataType(2) != ge::DT_INT64 ||
        context->GetInputDataType(3) != ge::DT_FLOAT ||
        context->GetInputDataType(4) != ge::DT_INT64 ||
        context->GetInputDataType(5) != ge::DT_UINT8 ||
        context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(2, ge::DT_INT64) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(3, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(4, ge::DT_INT64) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

class KairosDynamicPatchSplitFused : public OpDef {
public:
    explicit KairosDynamicPatchSplitFused(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("size").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("indices").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("to_divide").ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Output("x_output").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("mask_output").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("size_output").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("weights_output").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("indices_output").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("batch").AttrType(REQUIRED).Int();
        this->Attr("input_patches").AttrType(REQUIRED).Int();
        this->Attr("output_patches").AttrType(REQUIRED).Int();
        this->Attr("patch_size").AttrType(REQUIRED).Int();
        this->Attr("experts").AttrType(REQUIRED).Int();
        this->SetInferShape(timeseries_host::InferForecastShape<Params, ReadParams, OutputShapes>)
            .SetInferDataType(InferType);
        this->AICore().SetTiling(optiling::Tiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950pr_9579");
    }
};

OP_ADD(KairosDynamicPatchSplitFused);

}  // namespace ops
