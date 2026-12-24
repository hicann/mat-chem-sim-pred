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

namespace ops
{
class CsrPointTransformerAttentionAggregateFused : public OpDef
{
   public:
    explicit CsrPointTransformerAttentionAggregateFused(const char* name) : OpDef(name)
    {
        this->Input("row_ptr").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("source_index").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        const std::initializer_list<ge::DataType> floatingTypes{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
        this->Input("alpha_source").ParamType(REQUIRED).DataType(floatingTypes)
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("alpha_target").ParamType(REQUIRED).DataType(floatingTypes)
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("value").ParamType(REQUIRED).DataType(floatingTypes)
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("delta").ParamType(REQUIRED).DataType(floatingTypes)
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED).DataType(floatingTypes)
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
#ifdef GRAPH_OPP
        this->Attr("max_segment_size").AttrType(REQUIRED).Int();
        this->SetInferShape(GraphAdapter::InferShape).SetInferDataType(GraphAdapter::InferType);
        this->AICore().SetTiling(GraphAdapter::Tile);
#endif
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};
OP_ADD(CsrPointTransformerAttentionAggregateFused);
}  // namespace ops
