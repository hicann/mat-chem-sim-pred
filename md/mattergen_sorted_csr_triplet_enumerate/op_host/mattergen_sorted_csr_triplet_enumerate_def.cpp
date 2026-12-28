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
ge::graphStatus MattergenSortedCsrTripletEnumerateTiling(gert::TilingContext*);
ge::graphStatus MattergenSortedCsrTripletEnumeratePrepTiling(gert::TilingContext*);
ge::graphStatus MattergenSortedCsrTripletEnumerateWriteTiling(gert::TilingContext*);
}  // namespace optiling
namespace ge
{
graphStatus InferMattergenSortedCsrTripletEnumerateShape(gert::InferShapeContext*);
graphStatus InferMattergenSortedCsrTripletEnumerateDataType(gert::InferDataTypeContext*);
graphStatus InferMattergenSortedCsrTripletEnumeratePrepShape(gert::InferShapeContext*);
graphStatus InferMattergenSortedCsrTripletEnumeratePrepDataType(gert::InferDataTypeContext*);
graphStatus InferMattergenSortedCsrTripletEnumerateWriteShape(gert::InferShapeContext*);
graphStatus InferMattergenSortedCsrTripletEnumerateWriteDataType(gert::InferDataTypeContext*);
}  // namespace ge
namespace ops
{
class MattergenSortedCsrTripletEnumerate : public OpDef
{
   public:
    explicit MattergenSortedCsrTripletEnumerate(const char* name) : OpDef(name)
    {
        this->Input("sorted_value").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("rowptr").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ba").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ca").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ragged_idx").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("num_triplets").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("triplet_capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenSortedCsrTripletEnumerateShape)
            .SetInferDataType(ge::InferMattergenSortedCsrTripletEnumerateDataType);
        this->AICore().SetTiling(optiling::MattergenSortedCsrTripletEnumerateTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenSortedCsrTripletEnumerate);
class MattergenSortedCsrTripletEnumeratePrep : public OpDef
{
   public:
    explicit MattergenSortedCsrTripletEnumeratePrep(const char* name) : OpDef(name)
    {
        this->Input("sorted_value").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("rowptr").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("output_offset").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("num_triplets").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferMattergenSortedCsrTripletEnumeratePrepShape)
            .SetInferDataType(ge::InferMattergenSortedCsrTripletEnumeratePrepDataType);
        this->AICore().SetTiling(optiling::MattergenSortedCsrTripletEnumeratePrepTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenSortedCsrTripletEnumeratePrep);
class MattergenSortedCsrTripletEnumerateWrite : public OpDef
{
   public:
    explicit MattergenSortedCsrTripletEnumerateWrite(const char* name) : OpDef(name)
    {
        this->Input("sorted_value").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("rowptr").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("output_offset").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("num_triplets").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ba").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ca").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("id3_ragged_idx").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Attr("triplet_capacity").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMattergenSortedCsrTripletEnumerateWriteShape)
            .SetInferDataType(ge::InferMattergenSortedCsrTripletEnumerateWriteDataType);
        this->AICore().SetTiling(optiling::MattergenSortedCsrTripletEnumerateWriteTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MattergenSortedCsrTripletEnumerateWrite);
}  // namespace ops
