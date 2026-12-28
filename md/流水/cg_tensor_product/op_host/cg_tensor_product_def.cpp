/*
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

class CgTensorProduct : public OpDef
{
public:
    explicit CgTensorProduct(const char* name) : OpDef(name)
    {
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("b").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("w").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("path").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("l_1").AttrType(REQUIRED).Int();
        this->Attr("l_2").AttrType(REQUIRED).Int();
        this->Attr("out_width").AttrType(REQUIRED).Int();
#ifdef CG_TENSOR_PRODUCT_OPP
        this->SetInferShape(ge::InferCgTensorProductShape).SetInferDataType(ge::InferCgTensorProductDataType);
        this->AICore().SetTiling(optiling::TileCgTensorProduct);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(CgTensorProduct);

}  // namespace ops
