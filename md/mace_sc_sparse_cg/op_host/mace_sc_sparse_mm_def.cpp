/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_sc_sparse_mm_host.h"
#include "register/op_def_registry.h"
namespace optiling
{
ge::graphStatus MaceScSparseMmTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMaceScSparseMmShape(gert::InferShapeContext* context);
graphStatus InferMaceScSparseMmDataType(gert::InferDataTypeContext* context);
}  // namespace ge
namespace ops
{
class MaceScSparseMm : public OpDef
{
   public:
    explicit MaceScSparseMm(const char* name) : OpDef(name)
    {
        this->Input("a_t").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("xtm").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("tabf_j").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("tabf_v").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("tabf_w").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("tabf_val").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("out2").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMaceScSparseMmShape).SetInferDataType(ge::InferMaceScSparseMmDataType);
        this->AICore().SetTiling(optiling::MaceScSparseMmTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MaceScSparseMm);
}  // namespace ops
