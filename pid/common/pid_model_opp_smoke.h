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

#include "../../common/inc/opp_smoke.h"

namespace pid_smoke {
template <typename Query, typename Launch>
void BasisGemmFit(opp_smoke::Session& s, Query query, Launch launch)
{
    auto* dot = s.Tensor<float>({2, 2}, {6, 8, -6, 5});
    auto* basis_norm = s.Tensor<float>({2}, {3, 5});
    auto* y_energy = s.Tensor<float>({2}, {14, 13});
    auto* best_sse = s.Tensor<float>({2});
    auto* best_k = s.Tensor<float>({2});
    auto* best_idx = s.Tensor<int32_t>({2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(query(dot, basis_norm, y_energy, 2, 2, best_sse, best_k, best_idx, &bytes, &executor),
                     "GetWorkspaceSize");
    s.Execute(launch, bytes, executor);
    // Golden: pid/common/pid_basis_gemm_reference.py::reduce_best.
    s.Expect<float>(best_sse, {1.1999998F, 1}, 2e-4);
    s.Expect<float>(best_k, {1.6F, -2}, 2e-4);
    s.Expect<int32_t>(best_idx, {1, 0});
}

// IPDT has no leading feedback coefficient, FOPDT has one and SOPDT has two.
template <typename Query, typename Launch, typename... Coefficients>
void BatchRollout(opp_smoke::Session& s, Query query, Launch launch, const std::vector<int32_t>& expected_idx,
                  const std::vector<float>& expected_result, Coefficients... coefficients)
{
    auto* b = s.Tensor<float>({2}, {0.25F, 0.125F});
    auto* delay = s.Tensor<int32_t>({2}, {0, 1});
    auto* y0 = s.Tensor<float>({2}, {0, 0.25F});
    auto* sp = s.Tensor<float>({2}, {1, 1});
    // Two identical controllers in the partial second vector tile must tie-break to 768.
    std::vector<float> p(770), i(770), d(770);
    p[1] = 1.0F;
    i[1] = d[1] = 0.125F;
    p[768] = p[769] = 2.0F;
    i[768] = i[769] = 0.25F;
    d[768] = d[769] = 0.125F;
    auto* kp = s.Tensor<float>({770}, p);
    auto* ki = s.Tensor<float>({770}, i);
    auto* kd = s.Tensor<float>({770}, d);
    auto* best_result = s.Tensor<float>({2, 8});
    auto* best_idx = s.Tensor<int32_t>({2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(query(coefficients..., b, delay, y0, sp, kp, ki, kd, 2, 770, 8, 0, 0.5F, 0.02F, 1.0F,
                           0.02F, 0.001F, best_result, best_idx, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(launch, bytes, executor);
    s.Expect<int32_t>(best_idx, expected_idx);
    s.Expect<float>(best_result, expected_result, 2e-4);
}
}  // namespace pid_smoke
