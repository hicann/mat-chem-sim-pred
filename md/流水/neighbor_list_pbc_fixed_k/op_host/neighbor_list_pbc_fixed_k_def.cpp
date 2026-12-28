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

class NeighborListPbcFixedK : public OpDef
{
public:
    explicit NeighborListPbcFixedK(const char* name) : OpDef(name)
    {
        this->Input("pos").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("box").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("dist").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("num").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("r_cut").AttrType(REQUIRED).Float();
        this->Attr("k").AttrType(REQUIRED).Int();
#ifdef NEIGHBOR_LIST_PBC_FIXED_K_OPP
        this->SetInferShape(ge::InferNeighborListPbcFixedKShape)
            .SetInferDataType(ge::InferNeighborListPbcFixedKDataType);
        this->AICore().SetTiling(optiling::TileNeighborListPbcFixedK);
#endif
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(NeighborListPbcFixedK);

}  // namespace ops
