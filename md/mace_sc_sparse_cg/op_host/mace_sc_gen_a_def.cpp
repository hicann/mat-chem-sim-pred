/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_sc_gen_a_host.h"
#include "register/op_def_registry.h"
namespace optiling
{
ge::graphStatus MaceScGenATiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMaceScGenAShape(gert::InferShapeContext* context);
graphStatus InferMaceScGenADataType(gert::InferDataTypeContext* context);
}  // namespace ge
namespace ops
{
class MaceScGenA : public OpDef
{
   public:
    explicit MaceScGenA(const char* name) : OpDef(name)
    {
        this->Input("xt").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("z1").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("z2").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("a_t").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMaceScGenAShape).SetInferDataType(ge::InferMaceScGenADataType);
        this->AICore().SetTiling(optiling::MaceScGenATiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MaceScGenA);
}  // namespace ops
