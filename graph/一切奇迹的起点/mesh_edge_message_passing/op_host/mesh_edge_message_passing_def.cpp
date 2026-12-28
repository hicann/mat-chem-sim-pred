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

namespace ops {

class MeshEdgeMessagePassing : public OpDef {
public:
    explicit MeshEdgeMessagePassing(const char* name) : OpDef(name)
    {
        const char* kFloatInputs[] = {"node", "edge_attr", "we", "be", "wn", "bn"};
        this->Input("node").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        for (int i = 1; i < 6; ++i) {
            this->Input(kFloatInputs[i]).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        const char* kFloatOutputs[] = {"node_out", "edge_out"};
        for (int i = 0; i < 2; ++i) {
            this->Output(kFloatOutputs[i]).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        this->Attr("act").AttrType(REQUIRED).Int();
        this->Attr("residual").AttrType(REQUIRED).Bool();
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(MeshEdgeMessagePassing);

}
