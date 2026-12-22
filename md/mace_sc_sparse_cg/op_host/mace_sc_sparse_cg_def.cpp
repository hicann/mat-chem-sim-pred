/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_sc_sparse_cg_host.h"
#include "register/op_def_registry.h"
namespace optiling
{
ge::graphStatus MaceScSparseCgTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMaceScSparseCgShape(gert::InferShapeContext* context);
graphStatus InferMaceScSparseCgDataType(gert::InferDataTypeContext* context);
}  // namespace ge
namespace ops
{
class MaceScSparseCg : public OpDef
{
   public:
    explicit MaceScSparseCg(const char* name) : OpDef(name)
    {
        for (const char* input : {"x", "xt", "xtm", "z1", "z2", "z3", "u1"})
        {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        for (const char* input : {"tabf_j", "tabf_v", "tabf_w"})
        {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        }
        this->Input("tabf_val").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMaceScSparseCgShape).SetInferDataType(ge::InferMaceScSparseCgDataType);
        this->AICore().SetTiling(optiling::MaceScSparseCgTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MaceScSparseCg);
}  // namespace ops
