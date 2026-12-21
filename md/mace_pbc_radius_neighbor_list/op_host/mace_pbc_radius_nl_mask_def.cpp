/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Provenance: this mask-specific OpDef registration wrapper was created during the contribution refactor.
// It is derived from the MACE-OFF PBC implementation documented in docs/PROVENANCE.md, not copied from
// third-party OpDef source code.
#include "mace_pbc_radius_nl_mask_host.h"
#include "register/op_def_registry.h"

namespace optiling
{
ge::graphStatus MacePbcRadiusNlMaskTiling(gert::TilingContext* context);
}

namespace ge
{
graphStatus InferMacePbcRadiusNlMaskShape(gert::InferShapeContext* context);
graphStatus InferMacePbcRadiusNlMaskDataType(gert::InferDataTypeContext* context);
}  // namespace ge

namespace
{
void ConfigureMacePbcRadiusNlMaskInputsOutputs(ops::OpDef& def)
{
    def.Input("positions").ParamType(ops::REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    def.Input("ptr").ParamType(ops::REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    def.Input("cell").ParamType(ops::REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    def.Input("shifts").ParamType(ops::REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    def.Output("mask").ParamType(ops::REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
    def.Output("row_counts").ParamType(ops::REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    def.Output("row_graph").ParamType(ops::REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
}

void ConfigureMacePbcRadiusNlMaskKernel(ops::OpDef& def)
{
    def.Attr("cutoff").AttrType(ops::REQUIRED).Float();
    def.Attr("e_max").AttrType(ops::REQUIRED).Int();
    def.Attr("max_graph_n").AttrType(ops::REQUIRED).Int();
    def.SetInferShape(ge::InferMacePbcRadiusNlMaskShape).SetInferDataType(ge::InferMacePbcRadiusNlMaskDataType);
    def.AICore().SetTiling(optiling::MacePbcRadiusNlMaskTiling);
    def.AICore().AddConfig("ascend910b");
    def.AICore().AddConfig("ascend910_93");
    def.AICore().AddConfig("ascend910c");
}
}  // namespace

namespace ops
{
class MacePbcRadiusNlMask : public OpDef
{
   public:
    explicit MacePbcRadiusNlMask(const char* name) : OpDef(name)
    {
        ConfigureMacePbcRadiusNlMaskInputsOutputs(*this);
        ConfigureMacePbcRadiusNlMaskKernel(*this);
    }
};

OP_ADD(MacePbcRadiusNlMask);
}  // namespace ops
