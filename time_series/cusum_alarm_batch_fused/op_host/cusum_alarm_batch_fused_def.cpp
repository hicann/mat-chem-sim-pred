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
 * Pilot OpDef for CusumAlarmBatchFused.
 * Matches the experimental host ABI tensors/attrs. Full dual-phase ACLNN packaging
 * is completed via msopgen in the target repository workflow.
 */
class CusumAlarmBatchFused : public OpDef {
public:
    explicit CusumAlarmBatchFused(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("mu").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("driftK").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("thresholdH").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("sPos").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("sNeg").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("alarms").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Attr("batch_size").AttrType(REQUIRED).Int();
        this->Attr("seq_len").AttrType(REQUIRED).Int();
        this->Attr("reset_on_alarm").AttrType(REQUIRED).Int();
#ifdef CUSUM_ALARM_OPP
        this->SetInferShape(optiling::InferCusumShape).SetInferDataType(optiling::InferCusumType);
        this->AICore().SetTiling(optiling::TileCusum);
        this->AICore().AddConfig("ascend910b");
#else
        // Prototype SoC used in 950PR evidence; adjust when migrating to other chip lists.
        this->AICore().AddConfig("ascend950pr_9579");
#endif
    }
};

OP_ADD(CusumAlarmBatchFused);

}  // namespace ops
