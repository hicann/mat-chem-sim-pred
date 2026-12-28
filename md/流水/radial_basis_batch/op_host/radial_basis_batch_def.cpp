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

class RadialBasisBatch : public OpDef
{
public:
    explicit RadialBasisBatch(const char* name) : OpDef(name)
    {
        this->Input("d")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("rbf")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("r_c").AttrType(REQUIRED).Float();
        this->Attr("r_min").AttrType(REQUIRED).Float();
        this->Attr("n_b").AttrType(REQUIRED).Int();
        this->Attr("p").AttrType(REQUIRED).Int();
#ifdef RADIAL_BASIS_BATCH_OPP
        this->SetInferShape(ge::InferRadialBasisBatchShape).SetInferDataType(ge::InferRadialBasisBatchDataType);
        this->AICore().SetTiling(optiling::TileRadialBasisBatch);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(RadialBasisBatch);

}  // namespace ops
