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

class RadialBasisBatch : public OpDef {
public:
    explicit RadialBasisBatch(const char* name) : OpDef(name)
    {
        this->Input("d").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("idx").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("rbf").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("r_c").AttrType(OPTIONAL).Float(5.0f);
        this->Attr("r_min").AttrType(OPTIONAL).Float(0.5f);
        this->Attr("N_b").AttrType(OPTIONAL).Int(8);
        this->Attr("p").AttrType(OPTIONAL).Int(5);
#ifdef RBF_OPP_BUILD
        this->SetInferShape(ge::InferRadialBasisBatchShape)
            .SetInferDataType(ge::InferRadialBasisBatchDataType);
        this->AICore().SetTiling(optiling::TilingRadialBasisBatch);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(RadialBasisBatch);

}  // namespace ops
