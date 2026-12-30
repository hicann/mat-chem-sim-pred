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

void BindCgFloatParam(OpParamDef& p) { p.ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}); }

}  // namespace

class CgTensorProduct : public OpDef
{
   public:
    explicit CgTensorProduct(const char* name) : OpDef(name)
    {
        BindCgFloatParam(this->Input("a"));
        BindCgFloatParam(this->Input("b"));
        BindCgFloatParam(this->Input("w"));
        this->Input("path").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        BindCgFloatParam(this->Output("out"));
        this->Attr("l_1").AttrType(OPTIONAL).Int(1);
        this->Attr("l_2").AttrType(OPTIONAL).Int(1);
#ifdef CG_TENSOR_PRODUCT_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(CgTensorProduct);

}  // namespace ops
