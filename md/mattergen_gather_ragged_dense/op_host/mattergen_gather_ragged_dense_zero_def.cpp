/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mattergen_gather_ragged_dense_def_helper.h"
#include "mattergen_gather_ragged_dense_host.h"
#include "register/op_def_registry.h"

namespace optiling
{
ge::graphStatus MattergenGatherRaggedDenseZeroTiling(gert::TilingContext* context);
}
namespace ge
{
graphStatus InferMattergenGatherRaggedDenseZeroShape(gert::InferShapeContext* context);
graphStatus InferMattergenGatherRaggedDenseZeroDataType(gert::InferDataTypeContext* context);
}  // namespace ge

namespace ops
{
// Internal phase: zero out and materialize flat destination rows.
class MattergenGatherRaggedDenseZero : public OpDef
{
   public:
    explicit MattergenGatherRaggedDenseZero(const char* name) : OpDef(name)
    {
        mattergen_grd_def_detail::AddInput(*this, "src", ge::DT_FLOAT);
        mattergen_grd_def_detail::AddInput(*this, "id_edge", ge::DT_INT64);
        mattergen_grd_def_detail::AddInput(*this, "id_slot", ge::DT_INT64);
        mattergen_grd_def_detail::AddRequiredIntAttr(*this, "num_edges");
        mattergen_grd_def_detail::AddRequiredIntAttr(*this, "kmax");
        mattergen_grd_def_detail::AddOutput(*this, "out", ge::DT_FLOAT);
        mattergen_grd_def_detail::AddOutput(*this, "flat", ge::DT_INT64);
        this->SetInferShape(ge::InferMattergenGatherRaggedDenseZeroShape)
            .SetInferDataType(ge::InferMattergenGatherRaggedDenseZeroDataType);
        this->AICore().SetTiling(optiling::MattergenGatherRaggedDenseZeroTiling);
        mattergen_grd_def_detail::AddAscendConfigs(*this);
    }
};
OP_ADD(MattergenGatherRaggedDenseZero);
}  // namespace ops
