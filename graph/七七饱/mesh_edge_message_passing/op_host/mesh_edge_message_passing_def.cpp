/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"

namespace ops
{

namespace
{

void BindMempTensor(OpParamDef& param, ge::DataType dtype)
{
    param.ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}

}  // namespace

class MeshEdgeMessagePassing : public OpDef
{
public:
    explicit MeshEdgeMessagePassing(const char* name) : OpDef(name)
    {
        BindMempTensor(this->Input("node"), ge::DT_FLOAT);
        BindMempTensor(this->Input("edge_index"), ge::DT_INT32);
        BindMempTensor(this->Input("edge_attr"), ge::DT_FLOAT);
        BindMempTensor(this->Input("we"), ge::DT_FLOAT);
        BindMempTensor(this->Input("be"), ge::DT_FLOAT);
        BindMempTensor(this->Input("wn"), ge::DT_FLOAT);
        BindMempTensor(this->Input("bn"), ge::DT_FLOAT);
        BindMempTensor(this->Output("node_out"), ge::DT_FLOAT);
        BindMempTensor(this->Output("edge_out"), ge::DT_FLOAT);
        this->Attr("act").AttrType(OPTIONAL).Int(0);
        this->Attr("residual").AttrType(OPTIONAL).Bool(true);
#ifdef MESH_EDGE_MESSAGE_PASSING_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(MeshEdgeMessagePassing);

}  // namespace ops
