/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_opp_host.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(PidTuningRuleBatchTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, rule_count);
    TILING_DATA_FIELD_DEF(uint32_t, param_count);
    TILING_DATA_FIELD_DEF(uint32_t, diagnostic_count);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PidTuningRuleBatch, PidTuningRuleBatchTilingData)

namespace {
using namespace pid_opp;
using Data = PidTuningRuleBatchTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch;
    if (!Positive(ctx, 0, batch) || !Input(ctx, 0, {batch}) || !Input(ctx, 1, {batch}) ||
        !Input(ctx, 2, {batch}) || !Input(ctx, 3, {batch}) || !Output(ctx, 0, {batch, 3, 3}) ||
        !Output(ctx, 1, {batch, 3, 4})) return false;
    data.set_batch(batch);
    data.set_core_num(pid_scalar::kSingleCore);
    data.set_rule_count(3);
    data.set_param_count(3);
    data.set_diagnostic_count(4);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling

#define PID_OPP
#include "pid_tuning_rule_batch_def.h"
