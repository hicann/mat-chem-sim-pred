/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../graph_opp_host.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(CsrLightgcnK2WeightedSumFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, edges);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(float, alpha0);
TILING_DATA_FIELD_DEF(float, alpha1);
TILING_DATA_FIELD_DEF(float, alpha2);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CsrLightgcnK2WeightedSumFused, CsrLightgcnK2WeightedSumFusedTilingData)
}  // namespace optiling

namespace
{
struct Plan
{
    optiling::CsrLightgcnK2WeightedSumFusedTilingData data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs* attrs, gert::Shape& out)
    {
        const auto* alpha0 = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
        const auto* alpha1 = attrs ? attrs->GetAttrPointer<float>(1) : nullptr;
        const auto* alpha2 = attrs ? attrs->GetAttrPointer<float>(2) : nullptr;
        if (!alpha0 ||
            !std::isfinite(*alpha0) ||
            !alpha1 ||
            !std::isfinite(*alpha1) ||
            !alpha2 ||
            !std::isfinite(*alpha2)) return false;
        const auto n = s.Dim(3, 0);
        const auto c = s.Dim(3, 1);
        const auto e = s.Dim(1, 0);
        if (n <= 0 || n >= INT32_MAX || c <= 0 || c > 512 || e <= 0) return false;
        if (!s.Matches(0, {n + 1}) ||
            !s.Matches(1, {e}) ||
            !s.Matches(2, {e}) ||
            !s.Matches(3, {n, c})) return false;
        GraphOpp::SetShape(out, {n, c});
        // One block executes all stages in order; no cross-core dependency remains.
        workspace = static_cast<size_t>(n) * c * sizeof(float);
        data.set_nodes(n);
        data.set_edges(e);
        data.set_channels(c);
        data.set_coreNum(blocks);
        data.set_alpha0(*alpha0);
        data.set_alpha1(*alpha1);
        data.set_alpha2(*alpha2);
        data.set_reserved(0);
        return true;
    }
};
using GraphAdapter = GraphOpp::Adapter<Plan, 4, 2>;
}  // namespace

#define GRAPH_OPP
#include "csr_lightgcn_k2_weighted_sum_fused_def.h"
