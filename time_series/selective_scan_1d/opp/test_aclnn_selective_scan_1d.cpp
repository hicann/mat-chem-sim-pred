/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("aclnn_selective_scan1_d.h")
#include "aclnn_selective_scan1_d.h"
#else
#include "aclnn_selective_scan_1d.h"
#endif
#include "../../../common/inc/opp_smoke.h"

static void CheckCase(opp_smoke::Session& s, int64_t n)
{
    constexpr int64_t batch = 2, length = 3, dim = 2;
    const std::vector<float> u{1, -2, 3, 0.5F, -1, 1, -2, 1, 0, 2, 1, -3};
    const std::vector<float> delta{0.5F, 1, 1, 0.5F, 0.25F, 1, 1, 0.5F, 0.5F, 0.25F, 1, 0.5F};
    const std::vector<float> d{0.25F, -0.5F};
    std::vector<float> a(dim * n), b(batch * length * n), c(batch * length * n);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = -0.125F * (1 + i % 5);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = (static_cast<int>(i % 7) - 2) * 0.125F;
        c[i] = (static_cast<int>(i % 3) - 1) * 0.25F;
    }

    // Independent scalar FP64 recurrence, restarting state for each batch and channel.
    std::vector<float> expected(u.size());
    for (int64_t group = 0; group < batch * dim; ++group) {
        const int64_t channel = group % dim;
        std::vector<double> state(n, 0.0);
        for (int64_t t = 0; t < length; ++t) {
            const int64_t step = (group / dim) * length + t;
            const int64_t i = step * dim + channel;
            const double dt = delta[i];
            double y = u[i] * d[channel];
            for (int64_t j = 0; j < n; ++j) {
                state[j] = std::exp(dt * a[channel * n + j]) * state[j] + dt * b[step * n + j] * u[i];
                y += state[j] * c[step * n + j];
            }
            expected[i] = static_cast<float>(y);
        }
    }

    auto* input = s.Tensor<float>({batch, length, dim}, u);
    auto* dt = s.Tensor<float>({batch, length, dim}, delta);
    auto* decay = s.Tensor<float>({dim, n}, a);
    auto* update = s.Tensor<float>({batch, length, n}, b);
    auto* readout = s.Tensor<float>({batch, length, n}, c);
    auto* skip = s.Tensor<float>({dim}, d);
    auto* output = s.Tensor<float>({batch, length, dim});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnSelectiveScan1DGetWorkspaceSize(
        input, dt, decay, update, readout, skip, batch, length, dim, n, output, &bytes, &executor),
        "aclnnSelectiveScan1DGetWorkspaceSize");
    s.Execute(aclnnSelectiveScan1D, bytes, executor);
    s.Expect<float>(output, expected, 2e-5);
}

static void CheckConsecutiveStores(opp_smoke::Session& s)
{
    // Isolate the skip path: every time step must overwrite the previous UB value.
    constexpr int64_t length = 1025;
    std::vector<float> values(length);
    for (int64_t t = 0; t < length; ++t) {
        const float magnitude = static_cast<float>(t + 1);
        values[t] = t % 2 == 0 ? magnitude : -magnitude;
    }
    const std::vector<float> ones(length, 1.0F);
    auto* input = s.Tensor<float>({1, length, 1}, values);
    auto* dt = s.Tensor<float>({1, length, 1}, ones);
    auto* decay = s.Tensor<float>({1, 1}, {-1.0F});
    auto* update = s.Tensor<float>({1, length, 1}, std::vector<float>(length, 0.0F));
    auto* readout = s.Tensor<float>({1, length, 1}, ones);
    auto* skip = s.Tensor<float>({1}, {1.0F});
    auto* output = s.Tensor<float>({1, length, 1});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnSelectiveScan1DGetWorkspaceSize(
        input, dt, decay, update, readout, skip, 1, length, 1, 1, output, &bytes, &executor),
        "aclnnSelectiveScan1DGetWorkspaceSize");
    s.Execute(aclnnSelectiveScan1D, bytes, executor);
    s.Expect<float>(output, values);
}

static void Test(opp_smoke::Session& s)
{
    for (int64_t n : {1, 5, 16, 65, 4096}) {
        CheckCase(s, n);
    }
    CheckConsecutiveStores(s);
}

int main()
{
    return opp_smoke::Run(Test);
}
