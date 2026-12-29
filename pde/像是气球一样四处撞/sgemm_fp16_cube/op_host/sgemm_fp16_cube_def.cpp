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

void BindSgemmTensor(OpParamDef& param)
{
    param.ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}

}  // namespace

class SgemmFp16Cube : public OpDef
{
public:
    explicit SgemmFp16Cube(const char* name) : OpDef(name)
    {
        BindSgemmTensor(this->Input("a"));
        BindSgemmTensor(this->Input("b"));
        BindSgemmTensor(this->Output("c"));
        this->Attr("s_a").AttrType(OPTIONAL).Int(11);
        this->Attr("s_b").AttrType(OPTIONAL).Int(11);
        this->Attr("transpose_a").AttrType(OPTIONAL).Bool(false);
        this->Attr("transpose_b").AttrType(OPTIONAL).Bool(false);
#ifdef SGEMM_FP16_CUBE_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(SgemmFp16Cube);

}  // namespace ops
