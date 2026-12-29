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

class BodySliceExtract : public OpDef
{
   public:
    explicit BodySliceExtract(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> valueTypes{ge::DT_FLOAT, ge::DT_FLOAT16};
        const std::initializer_list<ge::DataType> indexTypes{ge::DT_INT32, ge::DT_INT32};
        const std::initializer_list<ge::Format> formats{ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("x").ParamType(REQUIRED).DataType(valueTypes).Format(formats);
        this->Input("starts").ParamType(REQUIRED).DataType(indexTypes).Format(formats);
        this->Input("sizes").ParamType(REQUIRED).DataType(indexTypes).Format(formats);
        this->Input("steps").ParamType(REQUIRED).DataType(indexTypes).Format(formats);
        this->Output("y").ParamType(REQUIRED).DataType(valueTypes).Format(formats);
        this->Attr("mode").AttrType(REQUIRED).Int();
        this->Attr("pad_value").AttrType(REQUIRED).Float();
#ifdef GEOMETRY_OPP
        this->SetInferShape(optiling::InferShape).SetInferDataType(optiling::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(BodySliceExtract);

}  // namespace ops
