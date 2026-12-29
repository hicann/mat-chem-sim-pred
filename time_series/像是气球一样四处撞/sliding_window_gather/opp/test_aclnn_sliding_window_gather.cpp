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
#include <stdexcept>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_sliding_window_gather.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

void RunCase(opp_smoke::Session& s, int64_t n, int64_t c, int64_t win, int64_t stride, int64_t dilation)
{
    if (stride <= 0)
    {
        throw std::invalid_argument("stride must be positive");
    }
    std::vector<float> xHost(static_cast<size_t>(n * c));
    for (size_t i = 0U; i < xHost.size(); ++i)
    {
        xHost[i] = static_cast<float>((i * 3U + 1U) % 257U) * 0.25F;
    }
    const int64_t span = (win - 1) * dilation + 1;
    const int64_t p = (stride > 0 && n >= span) ? ((n - span) / stride + 1) : 0;

    std::vector<float> expectedOut;
    std::vector<int32_t> expectedIdx;
    expectedOut.reserve(static_cast<size_t>(p * win * c));
    expectedIdx.reserve(static_cast<size_t>(p * win));
    for (int64_t w = 0; w < p; ++w)
    {
        for (int64_t i = 0; i < win; ++i)
        {
            const int64_t row = w * stride + i * dilation;
            expectedIdx.push_back(static_cast<int32_t>(row));
            for (int64_t ch = 0; ch < c; ++ch)
            {
                expectedOut.push_back(xHost[static_cast<size_t>(row * c + ch)]);
            }
        }
    }

    auto* x = s.Tensor<float>({n, c}, xHost);
    auto* out = s.Tensor<float>({p, win, c});
    auto* index = s.Tensor<int32_t>({p, win});
    uint64_t bytes = 0U;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnSlidingWindowGatherGetWorkspaceSize(x, win, stride, dilation, out, index, &bytes, &executor),
                     "aclnnSlidingWindowGatherGetWorkspaceSize");
    s.Execute(aclnnSlidingWindowGather, bytes, executor);
    s.Expect<float>(out, expectedOut, 0.0);
    s.Expect<int32_t>(index, expectedIdx);
}

void Test(opp_smoke::Session& s)
{
    // 1. Basic overlap (gather C=1 tiny)
    RunCase(s, 10, 1, 4, 3, 1);
    // 2. Dilation > 1 (non-commutative with stride)
    RunCase(s, 30, 1, 3, 4, 2);
    // 3. Linear tiny (C=2, non-overlapping)
    RunCase(s, 20, 2, 4, 4, 1);
    // 4. Unaligned C=13 generic fallback
    RunCase(s, 1000, 13, 64, 32, 1);
    // 5. Sparse gap vcopy (win=8, stride=16, C=1)
    RunCase(s, 1000, 1, 8, 16, 1);
    // 6. Medium 2x overlap (win=32, stride=16, C=4)
    RunCase(s, 1024, 4, 32, 16, 1);
    // 7. Wide 2x overlap ring (win=256, stride=128, C=64, sliceW=8192)
    RunCase(s, 4096, 64, 256, 128, 1);
    // 8. Large 4x overlap (win=256, stride=64, C=1, P >= 32)
    RunCase(s, 4096, 1, 256, 64, 1);
    // 9. Aligned multi-core linear (win=1024, stride=1024, C=1)
    RunCase(s, 16384, 1, 1024, 1024, 1);

    // 10. Invalid dilation > 64 rejected
    auto* xBad = s.Tensor<float>({10, 1}, std::vector<float>(10U, 0.0F));
    auto* outBad = s.Tensor<float>({1, 2, 1});
    auto* idxBad = s.Tensor<int32_t>({1, 2});
    uint64_t badBytes = 0U;
    aclOpExecutor* badExec = nullptr;
    if (aclnnSlidingWindowGatherGetWorkspaceSize(xBad, 2, 1, 65, outBad, idxBad, &badBytes, &badExec) == ACL_SUCCESS)
    {
        throw std::runtime_error("invalid dilation=65 was accepted");
    }
}

}  // namespace

int main() { return opp_smoke::Run(Test); }
