/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "register/op_def_registry.h"

namespace ops {

class BodySliceExtract : public OpDef {
public:
    explicit BodySliceExtract(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> fpTypes{ge::DT_FLOAT, ge::DT_FLOAT16};
        const std::vector<ge::DataType> i32Types{ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::Format> ndFmts{ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("x").ParamType(REQUIRED).DataType(fpTypes).Format(ndFmts).UnknownShapeFormat(ndFmts);
        for (const char* descPort : {"starts", "sizes", "steps"}) {
            this->Input(descPort).ParamType(REQUIRED).DataType(i32Types).Format(ndFmts).UnknownShapeFormat(ndFmts);
        }
        this->Output("y").ParamType(REQUIRED).DataType(fpTypes).Format(ndFmts).UnknownShapeFormat(ndFmts);
        this->Attr("mode").AttrType(REQUIRED).String();
        this->Attr("pad_value").AttrType(REQUIRED).Float();
#ifdef QJ_OPP_BUILD
        this->SetInferShape(optiling::BsInferShape);
        this->SetInferDataType(optiling::BsInferDataType);
        this->AICore().SetTiling(optiling::BsTilingFunc);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(BodySliceExtract);

}
