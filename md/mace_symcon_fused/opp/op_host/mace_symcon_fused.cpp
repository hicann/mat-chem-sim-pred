/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "../../common/mace_fused_opp_host.h"
#include "register/tilingdata_base.h"
#include "../mace_symcon_fused_tiling.h"

namespace optiling
{
// The direct kernels consume a 64-byte GM structure, including reserved words.
BEGIN_TILING_DATA_DEF(MaceSymconPayload)
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 16, words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MaceSymconFusedForward, MaceSymconPayload)
REGISTER_TILING_DATA_CLASS(MaceSymconFusedBackward, MaceSymconPayload)
static_assert(sizeof(MaceSymconTiling) == 16 * sizeof(uint32_t), "unexpected tiling ABI");

namespace
{
using mace_fused_host::InRange;
using mace_fused_host::Input;
using mace_fused_host::Matches;
using mace_fused_host::Output;

template <typename Context>
bool ReadAttributes(Context* ctx, MaceSymconTiling& data)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) return false;
    const auto* attrs = ctx->GetAttrs();
    const auto* rows = attrs->GetInt(0);
    const auto* elems = attrs->GetInt(1);
    const auto* out = attrs->GetInt(2);
    if (!InRange(rows, 1, INT32_MAX) || !InRange(elems, 1, MST_MAX_ELEM) || !out ||
        (*out != 1 && *out != MST_MAX_D_OUT)) return false;
    data.numRows = static_cast<uint32_t>(*rows);
    data.nElem = static_cast<uint32_t>(*elems);
    data.dOut = static_cast<uint32_t>(*out);
    return true;
}

template <bool Backward, typename Context>
bool Validate(Context* ctx, MaceSymconTiling& data)
{
    if (!ReadAttributes(ctx, data)) return false;
    const auto* xt = Input(ctx, 0);
    const auto* offsets = Input(ctx, Backward ? 2 : 1);
    const auto* coeff = Input(ctx, Backward ? 3 : 2);
    if (!xt || !offsets || !coeff || !Matches(*xt, gert::Shape({MST_ELL, data.numRows, MST_C})) ||
        !Matches(*offsets, gert::Shape({data.nElem + 1})) ||
        !Matches(*coeff, gert::Shape({data.nElem, data.dOut, MST_MT, MST_TILE, MST_C}))) return false;
    const gert::Shape y({data.numRows, data.dOut, MST_C});
    if (!Backward) return Output(ctx, 0, y);
    const auto* grad = Input(ctx, 1);
    return grad && Matches(*grad, y) && Output(ctx, 0, *xt);
}

ge::graphStatus Types(gert::InferDataTypeContext* ctx)
{
    if (!ctx) return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

template <bool Backward>
ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    MaceSymconTiling data{};
    return Validate<Backward>(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

template <bool Backward>
ge::graphStatus Tile(gert::TilingContext* ctx)
{
    MaceSymconTiling data{};
    if (!Validate<Backward>(ctx, data) || !mace_off_host::SetWorkspaceBytes(ctx, 0)) return ge::GRAPH_FAILED;
    const uint32_t tiles = (data.numRows + MST_TILE - 1) / MST_TILE;
    data.blockNum = mace_off_host::SelectBlockDim(tiles, mace_off_host::GetVectorCoreCount(ctx));
    return mace_fused_host::StorePayload(ctx, data);
}
}  // namespace
}  // namespace optiling

#define MACE_OPP
#include "mace_symcon_fused_def.h"
