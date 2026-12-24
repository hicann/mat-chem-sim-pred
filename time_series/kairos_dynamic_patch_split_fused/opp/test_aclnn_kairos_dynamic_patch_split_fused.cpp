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
#include "aclnn_kairos_dynamic_patch_split_fused.h"
#include "../../../common/inc/opp_smoke.h"

namespace {
void Test(opp_smoke::Session& s)
{
    auto* x = s.Tensor<float>({1, 1, 8}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto* mask = s.Tensor<float>({1, 1, 8}, {1, 1, 0, 1, 1, 1, 0, 1});
    auto* sizes = s.Tensor<int64_t>({1, 1}, {7});
    auto* weights = s.Tensor<float>({1, 1, 2}, {0.75F, 0.25F});
    auto* indices = s.Tensor<int64_t>({1, 1, 2}, {1, 0});
    auto* to_divide = s.Tensor<uint8_t>({1, 1}, {1});
    auto* x_output = s.Tensor<float>({1, 2, 8});
    auto* mask_output = s.Tensor<float>({1, 2, 8});
    auto* size_output = s.Tensor<int64_t>({1, 2});
    auto* weights_output = s.Tensor<float>({1, 2, 2});
    auto* indices_output = s.Tensor<int64_t>({1, 2, 2});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnKairosDynamicPatchSplitFusedGetWorkspaceSize(
        x, mask, sizes, weights, indices, to_divide, 1, 1, 2, 8, 2, x_output, mask_output, size_output,
        weights_output, indices_output, &bytes, &executor), "GetWorkspaceSize");
    s.Execute(aclnnKairosDynamicPatchSplitFused, bytes, executor);

    // Golden values from the independent NumPy reference in reference/reference.py.
    s.Expect<float>(x_output, {1, 2, 3, 0, 0, 0, 0, 0, 4, 5, 6, 7, 0, 0, 0, 0}, 1e-5);
    s.Expect<float>(mask_output, {1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0}, 1e-5);
    s.Expect<int64_t>(size_output, {3, 4});
    s.Expect<float>(weights_output, {0.75F, 0.25F, 0.75F, 0.25F}, 1e-5);
    s.Expect<int64_t>(indices_output, {1, 0, 1, 0});
}
} // namespace

int main() { return opp_smoke::Run(Test); }
