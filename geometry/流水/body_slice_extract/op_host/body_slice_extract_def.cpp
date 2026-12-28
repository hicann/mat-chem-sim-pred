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

class BodySliceExtract : public OpDef
{
public:
    explicit BodySliceExtract(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("starts").ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("sizes").ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("steps").ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("pad_mode").AttrType(REQUIRED).Int();
        this->Attr("pad_value").AttrType(REQUIRED).Float();
        this->Attr("s1").AttrType(REQUIRED).Int();
        this->Attr("s2").AttrType(REQUIRED).Int();
        this->Attr("s3").AttrType(REQUIRED).Int();
#ifdef BODY_SLICE_EXTRACT_OPP
        this->SetInferShape(ge::InferBodySliceExtractShape).SetInferDataType(ge::InferBodySliceExtractDataType);
        this->AICore().SetTiling(optiling::TileBodySliceExtract);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(BodySliceExtract);

}  // namespace ops
