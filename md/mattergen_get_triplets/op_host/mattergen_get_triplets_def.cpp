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
ge::graphStatus MattergenGetTripletsTiling(gert::TilingContext*);
ge::graphStatus MattergenGetTripletsPrepTiling(gert::TilingContext*);
ge::graphStatus MattergenGetTripletsWriteTiling(gert::TilingContext*);
}  // namespace optiling
namespace ge
{
graphStatus InferMattergenGetTripletsShape(gert::InferShapeContext*);
graphStatus InferMattergenGetTripletsDataType(gert::InferDataTypeContext*);
graphStatus InferMattergenGetTripletsPrepShape(gert::InferShapeContext*);
graphStatus InferMattergenGetTripletsPrepDataType(gert::InferDataTypeContext*);
graphStatus InferMattergenGetTripletsWriteShape(gert::InferShapeContext*);
graphStatus InferMattergenGetTripletsWriteDataType(gert::InferDataTypeContext*);
}  // namespace ge
namespace ops
{
class MattergenGetTriplets : public OpDef
{
   public:
    explicit MattergenGetTriplets(const char* name) : OpDef(name)
    {
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ba").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ca").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ragged_idx").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("num_triplets").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("num_atoms").AttrType(REQUIRED).Int();
        this->Attr("triplet_capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenGetTripletsShape).SetInferDataType(ge::InferMattergenGetTripletsDataType);
        this->AICore().SetTiling(optiling::MattergenGetTripletsTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenGetTriplets);
class MattergenGetTripletsPrep : public OpDef
{
   public:
    explicit MattergenGetTripletsPrep(const char* name) : OpDef(name)
    {
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("degree").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("start").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("target").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("csr").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("fill").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("output_offset").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("num_triplets").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("num_atoms").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenGetTripletsPrepShape)
            .SetInferDataType(ge::InferMattergenGetTripletsPrepDataType);
        this->AICore().SetTiling(optiling::MattergenGetTripletsPrepTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenGetTripletsPrep);
class MattergenGetTripletsWrite : public OpDef
{
   public:
    explicit MattergenGetTripletsWrite(const char* name) : OpDef(name)
    {
        this->Input("target").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("start").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("csr").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("output_offset").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("num_triplets").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ba").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ca").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ragged_idx").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("num_atoms").AttrType(REQUIRED).Int();
        this->Attr("triplet_capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenGetTripletsWriteShape)
            .SetInferDataType(ge::InferMattergenGetTripletsWriteDataType);
        this->AICore().SetTiling(optiling::MattergenGetTripletsWriteTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenGetTripletsWrite);
}  // namespace ops
