/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mace_symcon_fused_forward.h"
#include "aclnn_mace_symcon_fused_backward.h"
#include "../../../common/inc/opp_smoke.h"

namespace
{
void Test(opp_smoke::Session& s)
{
    // f = 2*x0 - x1 + x0*x1 + x0^3. Exercise each degree and the tail tile.
    constexpr int rows = 9, channels = 128, stride = rows * channels, lanes = 8 * channels;
    std::vector<float> coeff(968 * lanes), x(16 * stride), dy(stride), y(stride), dx(16 * stride);
    for (int i = 0; i < lanes; ++i)
    {
        coeff[i] = 2;
        coeff[lanes + i] = -1;
        coeff[17 * lanes + i] = 1;
        coeff[(16 + 136) * lanes + i] = 1;
    }
    for (int i = 0; i < stride; ++i)
    {
        const float a = x[i] = i % 5 - 2;
        const float b = x[stride + i] = i % 7 - 3;
        dy[i] = 1 + i % 3;
        y[i] = 2 * a - b + a * b + a * a * a;
        dx[i] = dy[i] * (2 + b + 3 * a * a);
        dx[stride + i] = dy[i] * (a - 1);
    }
    auto* xt = s.Tensor({16, rows, channels}, x);
    auto* offsets = s.Tensor<int32_t>({2}, {0, rows});
    auto* weights = s.Tensor({1, 1, 968, 8, channels}, coeff);
    auto* result = s.Tensor<float>({rows, 1, channels});
    auto* grad = s.Tensor({rows, 1, channels}, dy);
    auto* gx = s.Tensor<float>({16, rows, channels});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnMaceSymconFusedForwardGetWorkspaceSize(
        xt, offsets, weights, rows, 1, 1, result, &bytes, &executor), "forward workspace");
    s.Execute(aclnnMaceSymconFusedForward, bytes, executor);
    s.Expect(result, y);
    executor = nullptr;
    opp_smoke::Check(aclnnMaceSymconFusedBackwardGetWorkspaceSize(
        xt, grad, offsets, weights, rows, 1, 1, gx, &bytes, &executor), "backward workspace");
    s.Execute(aclnnMaceSymconFusedBackward, bytes, executor);
    s.Expect(gx, dx);
}
}  // namespace

int main() { return opp_smoke::Run(Test); }
