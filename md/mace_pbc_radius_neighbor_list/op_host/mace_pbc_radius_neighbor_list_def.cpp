/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mace_pbc_radius_neighbor_list_host.h"
#include "register/op_def_registry.h"
namespace optiling
{
ge::graphStatus MacePbcRadiusNeighborListTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMacePbcRadiusNeighborListShape(gert::InferShapeContext* context);
graphStatus InferMacePbcRadiusNeighborListDataType(gert::InferDataTypeContext* context);
}  // namespace ge
namespace ops
{
class MacePbcRadiusNeighborList : public OpDef
{
   public:
    explicit MacePbcRadiusNeighborList(const char* name) : OpDef(name)
    {
        this->Input("positions").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("ptr").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("cell").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("shifts").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("unit_shifts").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("num_edges_per_graph").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("num_edges_total").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("cutoff").AttrType(REQUIRED).Float();
        this->Attr("e_max").AttrType(REQUIRED).Int();
        this->Attr("max_graph_n").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferMacePbcRadiusNeighborListShape)
            .SetInferDataType(ge::InferMacePbcRadiusNeighborListDataType);
        this->AICore().SetTiling(optiling::MacePbcRadiusNeighborListTiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910c");
    }
};
OP_ADD(MacePbcRadiusNeighborList);
}  // namespace ops
