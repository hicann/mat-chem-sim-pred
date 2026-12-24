/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_batch_rollout_score_def.h"

namespace ops {
class PidSopdtBatchRolloutScore : public RolloutScoreOpDef {
public:
    explicit PidSopdtBatchRolloutScore(const char* name) : RolloutScoreOpDef(name)
    {
        this->Input("a1").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("a2").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        DefineRolloutScore();
#ifdef PID_OPP
        this->SetInferShape(optiling::Infer).SetInferDataType(pid_opp::InferTypes<ge::DT_FLOAT, ge::DT_INT32>);
        this->AICore().SetTiling(optiling::Tile);
#endif
    }
};

OP_ADD(PidSopdtBatchRolloutScore);
}  // namespace ops
