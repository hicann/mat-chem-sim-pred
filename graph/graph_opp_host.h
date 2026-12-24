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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace GraphOpp
{
inline const gert::Shape* Input(gert::TilingContext* ctx, size_t i)
{
    const auto* shape = ctx->GetInputShape(i);
    return shape ? &shape->GetStorageShape() : nullptr;
}

inline const gert::Shape* Input(gert::InferShapeContext* ctx, size_t i) { return ctx->GetInputShape(i); }

struct Shapes
{
    const gert::Shape* inputs[9]{};

    int64_t Dim(size_t i, size_t axis) const
    {
        return inputs[i] && axis < inputs[i]->GetDimNum() ? inputs[i]->GetDim(axis) : -1;
    }

    bool Matches(size_t i, std::initializer_list<int64_t> dims) const
    {
        if (!inputs[i] || inputs[i]->GetDimNum() != dims.size()) return false;
        size_t axis = 0;
        for (auto dim : dims)
        {
            if (dim < 0 || dim > INT32_MAX || Dim(i, axis++) != dim) return false;
        }
        return true;
    }
};

inline bool MatchesFeaturePair(const Shapes& s, int64_t n, int64_t e, int64_t c)
{
    return n > 0 && n < INT32_MAX && e > 0 && c > 0 && s.Matches(0, {n + 1}) &&
           s.Matches(1, {e}) && s.Matches(2, {n, c}) && s.Matches(3, {n, c});
}

// Match the direct Point Transformer and Hypergraph APIs. Bounds are supplied
// by the caller after validating CSR offsets, which are not part of the shape.
constexpr int64_t kAttentionRowLimit = 512;
constexpr bool ValidAttentionBound(int64_t bound, int64_t rows, int64_t entries)
{
    return bound > 0 && bound <= kAttentionRowLimit && rows > 0 && rows <= INT32_MAX &&
           entries > 0 && entries <= rows * bound;
}
static_assert(ValidAttentionBound(512, 2, 513), "total entries may exceed the row limit");
static_assert(!ValidAttentionBound(513, 2, 513), "reject oversized rows");
static_assert(!ValidAttentionBound(512, 1, 513), "reject insufficient row capacity");

inline bool ValidNegativeSlope(const float* slope)
{
    return slope && std::isfinite(*slope) && *slope >= 0.0F && *slope <= 1.0F;
}

struct AttentionShape
{
    const int64_t n, e, h, c;

    explicit AttentionShape(const Shapes& s) : n(s.Dim(2, 0)), e(s.Dim(1, 0)), h(s.Dim(2, 1)), c(s.Dim(2, 2)) {}

    bool Matches(const Shapes& s, int64_t maxChannels) const
    {
        return n > 0 && n < INT32_MAX && e > 0 && h > 0 && h <= 8 && c > 0 && c <= maxChannels &&
               s.Matches(0, {n + 1}) && s.Matches(1, {e}) && s.Matches(2, {n, h, c});
    }
};

inline void SetShape(gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    shape.SetDimNum(dims.size());
    size_t i = 0;
    for (auto dim : dims) shape.SetDim(i++, dim);
}

// One plan for inference and tiling keeps output allocation and device indexing in agreement.
template <typename Layout, size_t Count, size_t Feature>
struct Adapter
{
    template <typename Context>
    static bool Build(Context* ctx, Layout& plan, gert::Shape& out)
    {
        static_assert(Count <= 9 && Feature < Count, "invalid graph input count");
        Shapes shapes;
        for (size_t i = 0; i < Count; ++i)
        {
            shapes.inputs[i] = Input(ctx, i);
            if (!shapes.inputs[i]) return false;
        }
        return plan.Prepare(shapes, ctx->GetAttrs(), out);
    }

    static ge::graphStatus InferShape(gert::InferShapeContext* ctx)
    {
        Layout plan{};
        return ctx && ctx->GetOutputShape(0) && Build(ctx, plan, *ctx->GetOutputShape(0))
                   ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
    }

    static ge::graphStatus InferType(gert::InferDataTypeContext* ctx)
    {
        return ctx ? ctx->SetOutputDataType(0, ctx->GetInputDataType(Feature)) : ge::GRAPH_FAILED;
    }

    static ge::graphStatus Tile(gert::TilingContext* ctx)
    {
        Layout plan{};
        gert::Shape out;
        if (!ctx || !Build(ctx, plan, out) || !ctx->GetOutputShape(0)) return ge::GRAPH_FAILED;
        const auto& actual = ctx->GetOutputShape(0)->GetStorageShape();
        if (actual.GetDimNum() != out.GetDimNum()) return ge::GRAPH_FAILED;
        for (size_t i = 0; i < out.GetDimNum(); ++i)
        {
            if (actual.GetDim(i) != out.GetDim(i)) return ge::GRAPH_FAILED;
        }
        auto* raw = ctx->GetRawTilingData();
        auto* workspace = ctx->GetWorkspaceSizes(1);
        if (!raw || !raw->GetData() || raw->GetCapacity() < plan.data.GetDataSize() || !workspace)
            return ge::GRAPH_FAILED;
        plan.data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
        raw->SetDataSize(plan.data.GetDataSize());
        ctx->SetBlockDim(plan.blocks);
        workspace[0] = 0;
        if (plan.workspace != 0)
        {
            if (!ctx->GetPlatformInfo() || plan.workspace > SIZE_MAX - 31U) return ge::GRAPH_FAILED;
            platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
            const size_t systemBytes = platform.GetLibApiWorkSpaceSize();
            const size_t userBytes = ((plan.workspace + 31U) / 32U) * 32U;
            if (systemBytes > SIZE_MAX - userBytes) return ge::GRAPH_FAILED;
            // GetUserWorkspace skips the reserved Ascend C library area in the packaged kernel.
            workspace[0] = systemBytes + userBytes;
        }
        return ge::GRAPH_SUCCESS;
    }
};
}  // namespace GraphOpp
