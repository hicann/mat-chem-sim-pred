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

void BindQscTensor(OpParamDef& param, ge::DataType dtype)
{
    param.ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}

}  // namespace

class QuantScaleCalib : public OpDef
{
public:
    explicit QuantScaleCalib(const char* name) : OpDef(name)
    {
        BindQscTensor(this->Input("x"), ge::DT_FLOAT);
        BindQscTensor(this->Output("scale"), ge::DT_FLOAT);
        BindQscTensor(this->Output("zp"), ge::DT_INT32);
        BindQscTensor(this->Output("q"), ge::DT_INT8);
        this->Attr("mode").AttrType(OPTIONAL).Int(0);
        this->Attr("qmin").AttrType(OPTIONAL).Int(-128);
        this->Attr("qmax").AttrType(OPTIONAL).Int(127);
        this->Attr("percentile").AttrType(OPTIONAL).Float(99.99F);
#ifdef QUANT_SCALE_CALIB_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(QuantScaleCalib);

}  // namespace ops
