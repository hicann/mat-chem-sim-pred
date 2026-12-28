/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_tiling.h"
#include "register/op_def_registry.h"

namespace qiji_cg_host {

namespace {

ge::graphStatus InferCgShapeDef(gert::InferShapeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* aShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (aShape == nullptr || outShape == nullptr || aShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    int64_t outWidth = -1;
    if (outShape->GetDimNum() == 2 && outShape->GetDim(1) > 0) {
        outWidth = outShape->GetDim(1);
    }
    outShape->SetDimNum(2);
    outShape->SetDim(0, aShape->GetDim(0));
    outShape->SetDim(1, outWidth);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferCgDataTypeDef(gert::InferDataTypeContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

}

class CgTensorProductDef : public ops::OpDef {
public:
    explicit CgTensorProductDef(const char* name) : ops::OpDef(name) {
        const char* floatInputs[3] = {"a", "b", "w"};
        for (const char* port : floatInputs) {
            this->Input(port).ParamType(ops::REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        this->Input("path").ParamType(ops::REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(ops::REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("l_1").Int();
        this->Attr("l_2").Int();
        this->SetInferShape(InferCgShapeDef).SetInferDataType(InferCgDataTypeDef);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

}
