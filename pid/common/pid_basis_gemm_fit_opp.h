/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "pid_basis_gemm_fit_common.h"
#include "pid_opp_host.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(PidBasisGemmFitTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, candidates);
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

namespace {
using namespace pid_opp;
using Data = PidBasisGemmFitTilingData;

template <typename Context>
bool Validate(Context* ctx, Data& data)
{
    uint32_t batch, candidates;
    if (!Positive(ctx, 0, batch) || !Positive(ctx, 1, candidates) ||
        batch > UINT32_MAX - 15U || candidates > INT32_MAX || !Input(ctx, 0, {batch, candidates}) ||
        !Input(ctx, 1, {candidates}) || !Input(ctx, 2, {batch}) || !Output(ctx, 0, {batch}) ||
        !Output(ctx, 1, {batch}) || !Output(ctx, 2, {batch})) return false;
    data.set_batch(batch);
    data.set_candidates(candidates);
    data.set_core_num(pid_basis_gemm::ComputeCoreNum(batch));
    data.set_reserved(0);
    return true;
}

constexpr auto Infer = &pid_opp::Infer<Data, Validate>;
constexpr auto Tile = &pid_opp::Tile<Data, Validate>;
}  // namespace
}  // namespace optiling
