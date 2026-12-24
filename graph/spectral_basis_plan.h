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

#include "graph_opp_host.h"

namespace GraphOpp
{
template <typename Data, int BasisCount>
struct SpectralBasisPlan
{
    Data data;
    uint32_t blocks = 1;
    size_t workspace = 0;

    bool Prepare(const GraphOpp::Shapes& s, const gert::RuntimeAttrs*, gert::Shape& out)
    {
        const auto n = s.Dim(3, 0);
        const auto c = s.Dim(3, 1);
        const auto e = s.Dim(1, 0);
        if (n <= 0 || n >= INT32_MAX || c <= 0 || c > 4096 || e <= 0) return false;
        if (!s.Matches(0, {n + 1}) ||
            !s.Matches(1, {e}) ||
            !s.Matches(2, {e}) ||
            !s.Matches(3, {n, c})) return false;
        GraphOpp::SetShape(out, {BasisCount, n, c});
        // One block executes all stages in order; no cross-core dependency remains.
        data.set_nodes(n);
        data.set_edges(e);
        data.set_channels(c);
        data.set_coreNum(blocks);
        return true;
    }
};
}  // namespace GraphOpp
