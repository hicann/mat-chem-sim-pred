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

namespace ops {

class SlidingWindowGather : public OpDef {
public:
    explicit SlidingWindowGather(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("index").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("win").AttrType(OPTIONAL).Int(1024);
        this->Attr("stride").AttrType(OPTIONAL).Int(256);
        this->Attr("dilation").AttrType(OPTIONAL).Int(1);
#ifdef SWG_OPP_BUILD
        this->SetInferShape(ge::InferSlidingWindowGatherShape)
            .SetInferDataType(ge::InferSlidingWindowGatherDataType);
        this->AICore().SetTiling(optiling::TilingSlidingWindowGather);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SlidingWindowGather);

}  // namespace ops
