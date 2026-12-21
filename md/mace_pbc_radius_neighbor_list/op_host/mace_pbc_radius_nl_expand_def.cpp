/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_pbc_radius_nl_expand_host.h"
#include "register/op_def_registry.h"
namespace optiling
{
ge::graphStatus MacePbcRadiusNlExpandTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMacePbcRadiusNlExpandShape(gert::InferShapeContext* context);
graphStatus InferMacePbcRadiusNlExpandDataType(gert::InferDataTypeContext* context);
}  // namespace ge
namespace ops
{
class MacePbcRadiusNlExpand : public OpDef
{
   public:
    explicit MacePbcRadiusNlExpand(const char* name) : OpDef(name)
    {
        this->Input("sid_scratch").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("shifts").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("num_edges_total").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("unit_shifts").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("e_max").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMacePbcRadiusNlExpandShape)
            .SetInferDataType(ge::InferMacePbcRadiusNlExpandDataType);
        this->AICore().SetTiling(optiling::MacePbcRadiusNlExpandTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MacePbcRadiusNlExpand);
}  // namespace ops
