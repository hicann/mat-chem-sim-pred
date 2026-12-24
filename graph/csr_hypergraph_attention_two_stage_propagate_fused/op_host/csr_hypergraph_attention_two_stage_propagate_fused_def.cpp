/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../attention_op_def_common.h"

namespace ops
{
class CsrHypergraphAttentionTwoStagePropagateFused : public OpDef
{
   public:
    explicit CsrHypergraphAttentionTwoStagePropagateFused(const char* name) : OpDef(name)
    {
        this->Input("edge_row_ptr").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("node_index").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        GraphAttentionOpDef::RequiredFloatTensor(this->Input("edge_scale"));
        this->Input("node_row_ptr").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("edge_index").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("incidence_position").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        GraphAttentionOpDef::RequiredFloatTensor(this->Input("node_scale"));
        GraphAttentionOpDef::RequiredFloatTensor(this->Input("features"));
        GraphAttentionOpDef::RequiredFloatTensor(this->Input("attention_logits"));
        GraphAttentionOpDef::RequiredFloatTensor(this->Output("output"));
        this->Attr("negative_slope").AttrType(REQUIRED).Float();
#ifdef GRAPH_OPP
        this->Attr("max_edge_size").AttrType(REQUIRED).Int();
        this->Attr("max_node_degree").AttrType(REQUIRED).Int();
        this->SetInferShape(GraphAdapter::InferShape).SetInferDataType(GraphAdapter::InferType);
        this->AICore().SetTiling(GraphAdapter::Tile);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};
OP_ADD(CsrHypergraphAttentionTwoStagePropagateFused);
}  // namespace ops
