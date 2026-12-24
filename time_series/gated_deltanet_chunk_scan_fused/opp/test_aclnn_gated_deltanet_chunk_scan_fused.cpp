/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_gated_deltanet_chunk_scan_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* q = s.Tensor<float>({1, 1, 1, 8}, {2, 0, 0, 0, 0, 0, 0, 0});
    auto* k = s.Tensor<float>({1, 1, 1, 8}, {1, 0, 0, 0, 0, 0, 0, 0});
    auto* v = s.Tensor<float>({1, 1, 1, 8}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto* alpha = s.Tensor<float>({1, 1, 1}, {0.5F});
    auto* beta = s.Tensor<float>({1, 1, 1}, {0.25F});
    auto* initState = s.Tensor<float>({1, 1, 8, 8}, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1});
    auto* result = s.Tensor<float>({1, 1, 1, 8});
    auto* finalState = s.Tensor<float>({1, 1, 8, 8});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnGatedDeltanetChunkScanFusedGetWorkspaceSize(
        q, k, v, alpha, beta, initState, 1, 1, 1, 8, result, finalState, &bytes, &executor),
        "GetWorkspaceSize");
    s.Execute(aclnnGatedDeltanetChunkScanFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(result, {1, 1, 1.5F, 2, 2.5F, 3, 3.5F, 4}, 1e-5);
    s.Expect<float>(finalState, {0.5F, 0, 0, 0, 0, 0, 0, 0, 0.5F, 0.5F, 0, 0, 0, 0, 0, 0, 0.75F, 0, 0.5F, 0,
        0, 0, 0, 0, 1, 0, 0, 0.5F, 0, 0, 0, 0, 1.25F, 0, 0, 0, 0.5F, 0, 0, 0, 1.5F, 0, 0, 0, 0, 0.5F, 0, 0,
        1.75F, 0, 0, 0, 0, 0, 0.5F, 0, 2, 0, 0, 0, 0, 0, 0, 0.5F}, 1e-5);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
