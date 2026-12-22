/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mace_scatter_mul_add_host.h"
#include "register/op_def_registry.h"

namespace optiling
{
ge::graphStatus MaceScatterMulAddTiling(gert::TilingContext* context);
}

namespace ge
{
graphStatus InferMaceScatterMulAddShape(gert::InferShapeContext* context);
graphStatus InferMaceScatterMulAddDataType(gert::InferDataTypeContext* context);
}  // namespace ge

namespace ops
{
class MaceScatterMulAdd : public OpDef
{
   public:
    explicit MaceScatterMulAdd(const char* name) : OpDef(name)
    {
        this->Input("node_feats").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("edge_attrs").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("tp_weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("offsets").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("csr_e").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("csr_snd").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("perm").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMaceScatterMulAddShape).SetInferDataType(ge::InferMaceScatterMulAddDataType);
        this->AICore().SetTiling(optiling::MaceScatterMulAddTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};

OP_ADD(MaceScatterMulAdd);
}  // namespace ops
