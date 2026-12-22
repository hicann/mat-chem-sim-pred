/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_sma_bwd_host.h"
#include "register/op_def_registry.h"
namespace optiling
{
ge::graphStatus MaceSmaBwdTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMaceSmaBwdShape(gert::InferShapeContext* context);
graphStatus InferMaceSmaBwdDataType(gert::InferDataTypeContext* context);
}  // namespace ge
namespace ops
{
class MaceSmaBwd : public OpDef
{
   public:
    explicit MaceSmaBwd(const char* name) : OpDef(name)
    {
        this->Input("grad_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("node_feats").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("edge_attrs").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("tp_weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        for (const char* input : {"offsets", "csr_e", "csr_snd", "snd_offsets", "snd_e", "inv_perm"})
        {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        }
        this->Output("grad_node_feats").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("grad_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("grad_y").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMaceSmaBwdShape).SetInferDataType(ge::InferMaceSmaBwdDataType);
        this->AICore().SetTiling(optiling::MaceSmaBwdTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MaceSmaBwd);
}  // namespace ops
