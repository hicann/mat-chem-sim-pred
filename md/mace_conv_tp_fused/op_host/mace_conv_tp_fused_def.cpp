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
class MaceConvTpDef : public OpDef
{
   protected:
    explicit MaceConvTpDef(const char* name) : OpDef(name) {}

    void Configure()
    {
        this->Attr("num_edges").AttrType(REQUIRED).Int();
        this->Attr("dim_in1").AttrType(REQUIRED).Int();
        this->Attr("dim_out").AttrType(REQUIRED).Int();
        this->Attr("n_paths").AttrType(REQUIRED).Int();
        this->Attr("yt_len").AttrType(REQUIRED).Int();
        this->Attr("n_idx").AttrType(REQUIRED).Int();
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

class MaceConvTpFusedForward : public MaceConvTpDef
{
   public:
    explicit MaceConvTpFusedForward(const char* name) : MaceConvTpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("yt").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("w").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("plan").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
#ifdef MACE_OPP
        this->SetInferShape(optiling::Infer<false>).SetInferDataType(optiling::Types<false>);
        this->AICore().SetTiling(optiling::Tile<false>);
#endif
        Configure();
    }
};
OP_ADD(MaceConvTpFusedForward);

class MaceConvTpFusedBackward : public MaceConvTpDef
{
   public:
    explicit MaceConvTpFusedBackward(const char* name) : MaceConvTpDef(name)
    {
        this->Input("grad_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("yt").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("w").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("plan").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("grad_x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("grad_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("grad_yt").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
#ifdef MACE_OPP
        this->SetInferShape(optiling::Infer<true>).SetInferDataType(optiling::Types<true>);
        this->AICore().SetTiling(optiling::Tile<true>);
#endif
        Configure();
    }
};
OP_ADD(MaceConvTpFusedBackward);
}  // namespace ops
