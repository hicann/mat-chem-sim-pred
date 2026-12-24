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

namespace ops {

/**
 * Pilot OpDef for BatchedKalmanFilterRolloutFused.
 * Matches the experimental host ABI. Full dual-phase ACLNN packaging is completed
 * via msopgen in the target repository workflow.
 */
class BatchedKalmanFilterRolloutFused : public OpDef {
public:
    explicit BatchedKalmanFilterRolloutFused(const char* name) : OpDef(name)
    {
        this->Input("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("u").ParamType(OPTIONAL).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("x0").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("P0").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("FMat").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("BMat").ParamType(OPTIONAL).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("HMat").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("QMat").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("RMat").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("xOut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("POut").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("batch_size").AttrType(REQUIRED).Int();
        this->Attr("seq_len").AttrType(REQUIRED).Int();
        this->Attr("d_x").AttrType(REQUIRED).Int();
        this->Attr("d_z").AttrType(REQUIRED).Int();
        this->Attr("d_u").AttrType(REQUIRED).Int();
#ifdef BATCHED_KALMAN_FILTER_ROLLOUT_OPP
        this->SetInferShape(optiling::InferKalmanShape).SetInferDataType(optiling::InferKalmanType);
        this->AICore().SetTiling(optiling::TileKalman);
        this->AICore().AddConfig("ascend910b");
#else
        this->AICore().AddConfig("ascend950pr_9579");
#endif
    }
};

OP_ADD(BatchedKalmanFilterRolloutFused);

}  // namespace ops
