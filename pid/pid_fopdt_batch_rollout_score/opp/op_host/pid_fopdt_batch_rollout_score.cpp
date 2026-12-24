/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_rollout_opp_host.h"

namespace optiling {
REGISTER_TILING_DATA_CLASS(PidFopdtBatchRolloutScore, PidRolloutOppTilingData)

namespace {
ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    return InferRollout<5>(ctx);
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    return TileRollout<5>(ctx);
}
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_fopdt_batch_rollout_score_def.h"
