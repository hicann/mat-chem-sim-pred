// ----------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------

#include "fused_kan_spline_basis_linear_host.h"
#include "register/op_def_registry.h"
#include "../../common/op_def_utils.h"

namespace ops {
class FusedKanSplineBasisLinear : public OpDef {
public:
    explicit FusedKanSplineBasisLinear(const char* name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("grid").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("spline_weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("grid_size").AttrType(OPTIONAL).Int(8);

        this->SetInferShape(ops::InferShapeForFusedKanSplineBasisLinear)
            .SetInferDataType(ops::InferDataTypeForFusedKanSplineBasisLinear);
        this->AICore().SetTiling(optiling::TilingForFusedKanSplineBasisLinear);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(FusedKanSplineBasisLinear);
} // namespace ops
