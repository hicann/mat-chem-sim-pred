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
#include "aclnn_moirai2_partial_rotary_qk_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* query = s.Tensor<float>({1, 1, 1, 16}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
    auto* key = s.Tensor<float>({1, 1, 1, 16}, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17});
    auto* cosine = s.Tensor<float>({2, 8}, {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0});
    auto* sine = s.Tensor<float>({2, 8}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1});
    auto* sequence_id = s.Tensor<int64_t>({1, 1}, {1});
    auto* query_output = s.Tensor<float>({1, 1, 1, 16});
    auto* key_output = s.Tensor<float>({1, 1, 1, 16});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnMoirai2PartialRotaryQkFusedGetWorkspaceSize(
        query, key, cosine, sine, sequence_id, query_output, key_output, &bytes, &executor),
        "GetWorkspaceSize");
    s.Execute(aclnnMoirai2PartialRotaryQkFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(query_output, {-2, 1, -4, 3, -6, 5, -8, 7, 9, 10, 11, 12, 13, 14, 15, 16}, 1e-5);
    s.Expect<float>(key_output, {-3, 2, -5, 4, -7, 6, -9, 8, 10, 11, 12, 13, 14, 15, 16, 17}, 1e-5);
}
} // namespace

int main() { return opp_smoke::Run(Test); }
