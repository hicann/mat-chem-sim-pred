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

void BindRbbFloatOrHalf(OpParamDef& param)
{
    param.ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
}

void BindRbbInt32Pair(OpParamDef& param)
{
    param.ParamType(REQUIRED)
        .DataType({ge::DT_INT32, ge::DT_INT32})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
}

}  // namespace

class RadialBasisBatch : public OpDef
{
public:
    explicit RadialBasisBatch(const char* name) : OpDef(name)
    {
        BindRbbFloatOrHalf(this->Input("d"));
        BindRbbInt32Pair(this->Input("idx"));
        BindRbbFloatOrHalf(this->Output("rbf"));
        this->Attr("r_c").AttrType(OPTIONAL).Float(5.0F);
        this->Attr("r_min").AttrType(OPTIONAL).Float(0.5F);
        this->Attr("n_b").AttrType(OPTIONAL).Int(8);
        this->Attr("p").AttrType(OPTIONAL).Int(5);
#ifdef RADIAL_BASIS_BATCH_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
#endif
    }
};

OP_ADD(RadialBasisBatch);

}  // namespace ops
