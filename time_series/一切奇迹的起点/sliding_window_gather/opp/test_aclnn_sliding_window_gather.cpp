/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>
#include "acl/acl.h"
#include "aclnn_sliding_window_gather.h"
#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

void SwSmokeBasicStride(opp_smoke::Session& s)
{
    auto* x = s.Tensor<float>({10, 1}, {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F});
    auto* out = s.Tensor<float>({3, 4, 1});
    auto* idx = s.Tensor<int32_t>({3, 4});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnSlidingWindowGatherGetWorkspaceSize(x, 4, 3, 1, out, idx, &bytes, &executor),
        "aclnnSlidingWindowGatherGetWorkspaceSize");
    s.Execute(aclnnSlidingWindowGather, bytes, executor);
    s.Expect<float>(out, {0.0F, 1.0F, 2.0F, 3.0F, 3.0F, 4.0F, 5.0F, 6.0F, 6.0F, 7.0F, 8.0F, 9.0F}, 1e-5);
    s.Expect<int32_t>(idx, {0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9});
}

void SwSmokeDilated(opp_smoke::Session& s)
{
    auto* x = s.Tensor<float>({10, 1}, {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F});
    auto* out = s.Tensor<float>({1, 3, 1});
    auto* idx = s.Tensor<int32_t>({1, 3});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnSlidingWindowGatherGetWorkspaceSize(x, 3, 2, 4, out, idx, &bytes, &executor),
        "aclnnSlidingWindowGatherGetWorkspaceSize");
    s.Execute(aclnnSlidingWindowGather, bytes, executor);
    s.Expect<float>(out, {0.0F, 4.0F, 8.0F}, 1e-5);
    s.Expect<int32_t>(idx, {0, 4, 8});
}

void SwSmokeMultiChannel(opp_smoke::Session& s)
{
    std::vector<float> xv(16, 0.0F);
    for (int32_t i = 0; i < 16; ++i) {
        xv[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    auto* x = s.Tensor<float>({8, 2}, xv);
    auto* out = s.Tensor<float>({2, 4, 2});
    auto* idx = s.Tensor<int32_t>({2, 4});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnSlidingWindowGatherGetWorkspaceSize(x, 4, 4, 1, out, idx, &bytes, &executor),
        "aclnnSlidingWindowGatherGetWorkspaceSize");
    s.Execute(aclnnSlidingWindowGather, bytes, executor);
    s.Expect<float>(out, xv, 1e-5);
    s.Expect<int32_t>(idx, {0, 1, 2, 3, 4, 5, 6, 7});
}

void TestSwSmoke(opp_smoke::Session& s)
{
    SwSmokeBasicStride(s);
    SwSmokeDilated(s);
    SwSmokeMultiChannel(s);
}

}

int main()
{
    return opp_smoke::Run(TestSwSmoke);
}
