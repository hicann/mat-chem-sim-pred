/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <initializer_list>
#include <vector>

#include "register/op_def_registry.h"

namespace ops
{
namespace
{
// Forward and backward read the same node features, element offsets and coefficient tensor, take
// the same three sizes as attributes and run on the same SoCs. Both registrations are therefore
// built from tables instead of repeating the same OpDef calls for every tensor.
struct TensorSpec
{
    const char* name;
    ge::DataType dtype;
};

void AddTensors(OpDef& def, bool is_input, const std::vector<TensorSpec>& specs)
{
    for (const TensorSpec& spec : specs)
    {
        OpParamDef& param = is_input ? def.Input(spec.name) : def.Output(spec.name);
        param.ParamType(REQUIRED).DataType({spec.dtype}).Format({ge::FORMAT_ND});
    }
}

void AddSizes(OpDef& def)
{
    for (const char* size : {"num_rows", "n_elem", "d_out"})
    {
        def.Attr(size).AttrType(REQUIRED).Int();
    }
}

void AddSocVersions(OpDef& def) { def.AICore().AddConfig("ascend910b").AddConfig("ascend910_93"); }
}  // namespace

class MaceSymconFusedForward : public OpDef
{
   public:
    explicit MaceSymconFusedForward(const char* name) : OpDef(name)
    {
        AddTensors(*this, true, {{"xt", ge::DT_FLOAT}, {"eoff", ge::DT_INT32}, {"a", ge::DT_FLOAT}});
        AddTensors(*this, false, {{"out", ge::DT_FLOAT}});
#ifdef MACE_OPP
        this->SetInferShape(optiling::Infer<false>).SetInferDataType(optiling::Types);
        this->AICore().SetTiling(optiling::Tile<false>);
#endif
        AddSizes(*this);
        AddSocVersions(*this);
    }
};
OP_ADD(MaceSymconFusedForward);

class MaceSymconFusedBackward : public OpDef
{
   public:
    explicit MaceSymconFusedBackward(const char* name) : OpDef(name)
    {
        AddTensors(*this, true,
                   {{"xt", ge::DT_FLOAT}, {"grad_out", ge::DT_FLOAT}, {"eoff", ge::DT_INT32}, {"a", ge::DT_FLOAT}});
        AddTensors(*this, false, {{"grad_xt", ge::DT_FLOAT}});
#ifdef MACE_OPP
        this->SetInferShape(optiling::Infer<true>).SetInferDataType(optiling::Types);
        this->AICore().SetTiling(optiling::Tile<true>);
#endif
        AddSizes(*this);
        AddSocVersions(*this);
    }
};
OP_ADD(MaceSymconFusedBackward);
}  // namespace ops
