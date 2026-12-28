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

namespace optiling
{
ge::graphStatus MattergenReorderSymmetricEdgesTiling(gert::TilingContext* context);
ge::graphStatus MattergenReorderSymmetricEdgesPrepTiling(gert::TilingContext* context);
ge::graphStatus MattergenReorderSymmetricEdgesWriteTiling(gert::TilingContext* context);
}  // namespace optiling
namespace ge
{
graphStatus InferMattergenReorderSymmetricEdgesShape(gert::InferShapeContext* context);
graphStatus InferMattergenReorderSymmetricEdgesDataType(gert::InferDataTypeContext* context);
graphStatus InferMattergenReorderSymmetricEdgesPrepShape(gert::InferShapeContext* context);
graphStatus InferMattergenReorderSymmetricEdgesPrepDataType(gert::InferDataTypeContext* context);
graphStatus InferMattergenReorderSymmetricEdgesWriteShape(gert::InferShapeContext* context);
graphStatus InferMattergenReorderSymmetricEdgesWriteDataType(gert::InferDataTypeContext* context);
}  // namespace ge

namespace ops
{
class MattergenReorderSymmetricEdges : public OpDef
{
   public:
    explicit MattergenReorderSymmetricEdges(const char* name) : OpDef(name)
    {
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("cell_offsets").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("neighbors").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("edge_dist").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("edge_vector").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("edge_index_out").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("cell_offsets_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("neighbors_new").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("edge_dist_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("edge_vector_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("num_edges_out").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("edge_capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenReorderSymmetricEdgesShape)
            .SetInferDataType(ge::InferMattergenReorderSymmetricEdgesDataType);
        this->AICore().SetTiling(optiling::MattergenReorderSymmetricEdgesTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenReorderSymmetricEdges);

class MattergenReorderSymmetricEdgesPrep : public OpDef
{
   public:
    explicit MattergenReorderSymmetricEdgesPrep(const char* name) : OpDef(name)
    {
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("cell_offsets").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("neighbors").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("pos").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("image").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("kept_per_image").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("neighbors_new").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("num_edges_out").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMattergenReorderSymmetricEdgesPrepShape)
            .SetInferDataType(ge::InferMattergenReorderSymmetricEdgesPrepDataType);
        this->AICore().SetTiling(optiling::MattergenReorderSymmetricEdgesPrepTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenReorderSymmetricEdgesPrep);

class MattergenReorderSymmetricEdgesWrite : public OpDef
{
   public:
    explicit MattergenReorderSymmetricEdgesWrite(const char* name) : OpDef(name)
    {
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("cell_offsets").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("edge_dist").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("edge_vector").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("pos").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("image").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("kept_per_image").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("num_edges_out").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("edge_index_out").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("cell_offsets_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("edge_dist_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("edge_vector_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("edge_capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenReorderSymmetricEdgesWriteShape)
            .SetInferDataType(ge::InferMattergenReorderSymmetricEdgesWriteDataType);
        this->AICore().SetTiling(optiling::MattergenReorderSymmetricEdgesWriteTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenReorderSymmetricEdgesWrite);
}  // namespace ops
