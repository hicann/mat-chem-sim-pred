/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mace_conv_tp_fused_forward.h"
#include "aclnn_mace_conv_tp_fused_backward.h"
#include "../../../common/inc/opp_smoke.h"
#include "../mace_conv_tp_fused_tiling.h"

namespace
{
constexpr int32_t edges = 4, channels = 128;
constexpr int32_t count = MCT_OFF_BCAST + 8 + 2 * edges * 8;

void BuildScalarPlan(std::vector<int32_t>& words, std::vector<int32_t>& table)
{
    // Single scalar path: out[e,c] = x[e,c] * w[e,c] * yt[e]. Only the
    // identity gathers of the d=1 block and its broadcast/reduction are used.
    words[0] = words[1] = words[2] = words[5] = words[11] = words[14] = 1;
    words[3] = words[4] = words[6] = channels;
    words[7] = count;
    words[8] = words[9] = 8;
    for (int32_t c = 0; c < channels; ++c) table[MCT_OFF_A + c] = table[MCT_OFF_B + c] = 4 * c;
    for (int32_t e = 0; e < edges; ++e)
    {
        for (int32_t slot = 0; slot < 2; ++slot)
        {
            table[MCT_OFF_BCAST + 2 * e + slot] = 4 * e;
            table[MCT_OFF_BCAST + 8 + (slot * edges + e) * 8] = 4 * (2 * e + slot);
        }
    }
}

void Test(opp_smoke::Session& s)
{
    std::vector<int32_t> words(MCT_PLAN_WORDS), table(count);
    BuildScalarPlan(words, table);
    std::vector<float> y{1, -2, 3, 4}, xv(edges * channels), wv(xv.size()), dy(xv.size());
    std::vector<float> out(xv.size()), dx(xv.size()), dw(xv.size()), dyt(edges);
    for (int32_t i = 0; i < edges * channels; ++i)
    {
        const int32_t e = i / channels;
        xv[i] = 1 + i % 7;
        wv[i] = 2 + i % 5;
        dy[i] = 1 + i % 3;
        out[i] = xv[i] * wv[i] * y[e];
        dx[i] = dy[i] * wv[i] * y[e];
        dw[i] = dy[i] * xv[i] * y[e];
        dyt[e] += dy[i] * xv[i] * wv[i];
    }

    auto* x = s.Tensor({edges, channels}, xv);
    auto* yt = s.Tensor({edges, 1}, y);
    auto* w = s.Tensor({edges, 1, channels}, wv);
    auto* plan = s.Tensor({MCT_PLAN_WORDS}, words);
    auto* idx = s.Tensor({count}, table);
    auto* result = s.Tensor<float>({edges, channels});
    auto* grad = s.Tensor({edges, channels}, dy);
    auto* gx = s.Tensor<float>({edges, channels});
    auto* gw = s.Tensor<float>({edges, 1, channels});
    auto* gy = s.Tensor<float>({edges, 1});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnMaceConvTpFusedForwardGetWorkspaceSize(
        x, yt, w, plan, idx, edges, channels, channels, 1, 1, count, result, &bytes, &executor), "forward workspace");
    s.Execute(aclnnMaceConvTpFusedForward, bytes, executor);
    s.Expect(result, out);
    executor = nullptr;
    opp_smoke::Check(aclnnMaceConvTpFusedBackwardGetWorkspaceSize(
        grad, x, yt, w, plan, idx, edges, channels, channels, 1, 1, count, gx, gw, gy, &bytes, &executor),
        "backward workspace");
    s.Execute(aclnnMaceConvTpFusedBackward, bytes, executor);
    s.Expect(gx, dx);
    s.Expect(gw, dw);
    s.Expect(gy, dyt);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
