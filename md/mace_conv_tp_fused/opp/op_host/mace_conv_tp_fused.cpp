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
#include "../mace_conv_tp_fused_tiling.h"

namespace optiling
{
// The direct kernels consume a 64-byte GM structure, including reserved words.
BEGIN_TILING_DATA_DEF(MaceConvTpPayload)
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 16, words);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MaceConvTpFusedForward, MaceConvTpPayload)
REGISTER_TILING_DATA_CLASS(MaceConvTpFusedBackward, MaceConvTpPayload)
static_assert(sizeof(MaceConvTpTiling) == 16 * sizeof(uint32_t), "unexpected tiling ABI");

namespace
{
using mace_fused_host::InRange;
using mace_fused_host::Input;
using mace_fused_host::Matches;
using mace_fused_host::Output;

template <typename Context>
bool ReadAttributes(Context* ctx, MaceConvTpTiling& data)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) return false;
    const auto* attrs = ctx->GetAttrs();
    const auto* edges = attrs->GetInt(0);
    const auto* in = attrs->GetInt(1);
    const auto* out = attrs->GetInt(2);
    const auto* paths = attrs->GetInt(3);
    const auto* len = attrs->GetInt(4);
    const auto* count = attrs->GetInt(5);
    if (!InRange(edges, 1, INT32_MAX) || !InRange(in, MCT_MUL, MCT_MAX_DIM_IN1) ||
        !InRange(out, MCT_MUL, MCT_MAX_DIM_OUT) || !InRange(paths, 1, MCT_MAX_PATHS) ||
        !InRange(len, 1, MCT_MAX_YT_LEN) || !count || *count != MctIndexWords(static_cast<u32>(*len))) return false;
    data.numEdges = static_cast<uint32_t>(*edges);
    data.dimIn1 = static_cast<uint32_t>(*in);
    data.dimOut = static_cast<uint32_t>(*out);
    data.nPaths = static_cast<uint32_t>(*paths);
    data.ytLen = static_cast<uint32_t>(*len);
    data.nIdx = static_cast<uint32_t>(*count);
    return true;
}

template <bool Backward, typename Context>
bool Validate(Context* ctx, MaceConvTpTiling& data)
{
    if (!ReadAttributes(ctx, data)) return false;
    const size_t start = Backward ? 1 : 0;
    const auto* x = Input(ctx, start);
    const auto* yt = Input(ctx, start + 1);
    const auto* w = Input(ctx, start + 2);
    const auto* plan = Input(ctx, start + 3);
    const auto* idx = Input(ctx, start + 4);
    if (!x || !yt || !w || !plan || !idx || !Matches(*x, gert::Shape({data.numEdges, data.dimIn1})) ||
        !Matches(*yt, gert::Shape({data.numEdges, data.ytLen})) ||
        !Matches(*w, gert::Shape({data.numEdges, data.nPaths, MCT_MUL})) ||
        !Matches(*plan, gert::Shape({MCT_PLAN_WORDS})) || !Matches(*idx, gert::Shape({data.nIdx}))) return false;
    const gert::Shape y({data.numEdges, data.dimOut});
    if (!Backward) return Output(ctx, 0, y);
    const auto* grad = Input(ctx, 0);
    return grad && Matches(*grad, y) && Output(ctx, 0, *x) && Output(ctx, 1, *w) && Output(ctx, 2, *yt);
}

template <bool Backward>
ge::graphStatus Types(gert::InferDataTypeContext* ctx)
{
    if (!ctx) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < (Backward ? 3U : 1U); ++i) ctx->SetOutputDataType(i, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

template <bool Backward>
ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    MaceConvTpTiling data{};
    return Validate<Backward>(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

template <bool Backward>
ge::graphStatus Tile(gert::TilingContext* ctx)
{
    MaceConvTpTiling data{};
    if (!Validate<Backward>(ctx, data) || !mace_off_host::SetWorkspaceBytes(ctx, 0)) return ge::GRAPH_FAILED;
    data.blockNum = mace_off_host::SelectBlockDim(data.numEdges, mace_off_host::GetVectorCoreCount(ctx));
    data.edgesPerCore = (data.numEdges + data.blockNum - 1) / data.blockNum;
    return mace_fused_host::StorePayload(ctx, data);
}
}  // namespace
}  // namespace optiling

#define MACE_OPP
#include "mace_conv_tp_fused_def.h"
