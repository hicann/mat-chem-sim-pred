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

void BindFloatNdParam(OpParamDef& param, bool isOptional)
{
    param.ParamType(isOptional ? OPTIONAL : REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
}

}  // namespace

class RevinNorm : public OpDef
{
   public:
    explicit RevinNorm(const char* name) : OpDef(name)
    {
        BindFloatNdParam(this->Input("x"), false);
        BindFloatNdParam(this->Input("gamma"), true);
        BindFloatNdParam(this->Input("beta"), true);

        BindFloatNdParam(this->Output("y"), false);
        BindFloatNdParam(this->Output("mean"), false);
        BindFloatNdParam(this->Output("std"), false);

        this->Attr("eps").AttrType(OPTIONAL).Float(1e-5F);
        this->Attr("affine").AttrType(OPTIONAL).Bool(false);
#ifdef REVIN_NORM_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(RevinNorm);

}  // namespace ops
