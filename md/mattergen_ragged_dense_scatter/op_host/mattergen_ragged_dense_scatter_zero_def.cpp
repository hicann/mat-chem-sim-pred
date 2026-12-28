/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mattergen_ragged_dense_scatter_host.h"
#include "register/op_def_registry.h"

namespace optiling
{
ge::graphStatus MattergenRaggedDenseScatterZeroTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMattergenRaggedDenseScatterZeroShape(gert::InferShapeContext* context);
graphStatus InferMattergenRaggedDenseScatterZeroDataType(gert::InferDataTypeContext* context);
}  // namespace ge

namespace ops
{
// Internal phase: hidden from the installed ACLNN API by op_api_exports.map.
class MattergenRaggedDenseScatterZero : public OpDef
{
   public:
    explicit MattergenRaggedDenseScatterZero(const char* name) : OpDef(name)
    {
        this->Input("src").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("id_edge").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("id_slot").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("flat").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("num_edges").AttrType(REQUIRED).Int();
        this->Attr("kmax").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenRaggedDenseScatterZeroShape)
            .SetInferDataType(ge::InferMattergenRaggedDenseScatterZeroDataType);
        this->AICore().SetTiling(optiling::MattergenRaggedDenseScatterZeroTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenRaggedDenseScatterZero);
}  // namespace ops
