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

void BindEicTensor(OpParamDef& param, ge::DataType dtype)
{
    param.ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}

}  // namespace

class EdgeIndexCoalesce : public OpDef
{
public:
    explicit EdgeIndexCoalesce(const char* name) : OpDef(name)
    {
        BindEicTensor(this->Input("src"), ge::DT_INT32);
        BindEicTensor(this->Input("dst"), ge::DT_INT32);
        BindEicTensor(this->Input("attr"), ge::DT_FLOAT);
        BindEicTensor(this->Output("out_src"), ge::DT_INT32);
        BindEicTensor(this->Output("out_dst"), ge::DT_INT32);
        BindEicTensor(this->Output("out_attr"), ge::DT_FLOAT);
        BindEicTensor(this->Output("inverse"), ge::DT_INT32);
        this->Attr("num_nodes").AttrType(REQUIRED).Int();
#ifdef EDGE_INDEX_COALESCE_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(EdgeIndexCoalesce);

}  // namespace ops
