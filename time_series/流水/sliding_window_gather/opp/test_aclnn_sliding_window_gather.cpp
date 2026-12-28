/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_sliding_window_gather.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cmath>
#include <cstdint>
#include <vector>

static void RunCase(opp_smoke::Session& s, int64_t n, int64_t c, int64_t win, int64_t stride, int64_t dilation)
{
    const int64_t span = (win - 1) * dilation + 1;
    if (stride == 0 || stride < 0) {
        return;
    }
    const int64_t p = (n >= span) ? ((n - span) / stride + 1) : 0;

    std::vector<float> xVals(static_cast<size_t>(n * c));
    for (size_t i = 0; i < xVals.size(); ++i)
    {
        xVals[i] = static_cast<float>(i) * 0.25F - 3.0F;
    }

    std::vector<float> expOut(static_cast<size_t>(p * win * c));
    std::vector<int32_t> expIdx(static_cast<size_t>(p * win));
    for (int64_t w = 0; w < p; ++w)
    {
        for (int64_t j = 0; j < win; ++j)
        {
            const int64_t srcRow = w * stride + j * dilation;
            expIdx[static_cast<size_t>(w * win + j)] = static_cast<int32_t>(srcRow);
            for (int64_t ch = 0; ch < c; ++ch)
            {
                expOut[static_cast<size_t>((w * win + j) * c + ch)] = xVals[static_cast<size_t>(srcRow * c + ch)];
            }
        }
    }

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* x = s.Tensor<float>({n, c}, xVals);
    auto* out = s.Tensor<float>({p, win, c});
    auto* idx = s.Tensor<int32_t>({p, win});
    opp_smoke::Check(
        aclnnSlidingWindowGatherGetWorkspaceSize(x, win, stride, dilation, out, idx, &wsBytes, &executor),
        "aclnnSlidingWindowGatherGetWorkspaceSize");
    s.Execute(aclnnSlidingWindowGather, wsBytes, executor);
    s.Expect<float>(out, expOut, 0.0);
    s.Expect<int32_t>(idx, expIdx, 0.0);
}

static void Test(opp_smoke::Session& s)
{
    // 1. Small 1D overlap (MIX gather1d fast path)
    RunCase(s, 10, 1, 4, 3, 1);
    // 2. Small contiguous copy (MIX copy fast path)
    RunCase(s, 20, 2, 4, 4, 1);
    // 3. Small 2D overlap (MIX gather_w4c2 fast path)
    RunCase(s, 24, 2, 4, 2, 1);
    // 4. Dilated window (MIX gather1d fast path)
    RunCase(s, 30, 1, 3, 4, 2);
    // 5. Sparse strided (MIX sparse_w8 fast path)
    RunCase(s, 200, 1, 8, 16, 1);
    // 6. Medium half-overlap non-aligned channels (AIV fallback)
    RunCase(s, 1000, 13, 64, 32, 1);
    // 7. Large contiguous 1D (AIV contig_1shot fast path)
    RunCase(s, 16384, 1, 4096, 4096, 1);
    // 8. Large 4x overlap (AIV ov4x_dbuf8 fast path)
    RunCase(s, 40000, 1, 1024, 256, 1);
}

int main()
{
    return opp_smoke::Run(Test);
}
