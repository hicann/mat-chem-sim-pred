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

class MeshEdgeMessagePassing : public OpDef
{
public:
    explicit MeshEdgeMessagePassing(const char* name) : OpDef(name)
    {
        AddReqInput("node", ge::DT_FLOAT);
        AddReqInput("edge_index", ge::DT_INT32);
        const char* floatInputs[] = {"edge_attr", "we", "be", "wn", "bn"};
        for (const char* key : floatInputs)
        {
            AddReqInput(key, ge::DT_FLOAT);
        }
        const char* floatOutputs[] = {"node_out", "edge_out"};
        for (const char* key : floatOutputs)
        {
            this->Output(key).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        this->Attr("act").AttrType(REQUIRED).Int();
        this->Attr("residual").AttrType(REQUIRED).Bool();
#ifdef MESH_EDGE_MESSAGE_PASSING_OPP
        this->SetInferShape(ge::InferMeshEdgeMessagePassingShape)
            .SetInferDataType(ge::InferMeshEdgeMessagePassingDataType);
        this->AICore().SetTiling(optiling::TileMeshEdgeMessagePassing);
#endif
        this->AICore().AddConfig("ascend910b");
    }

private:
    void AddReqInput(const char* key, ge::DataType dtype)
    {
        this->Input(key).ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND});
    }
};

OP_ADD(MeshEdgeMessagePassing);

}  // namespace ops
