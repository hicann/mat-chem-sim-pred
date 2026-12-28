/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_patch_embed_overlap.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cstdint>
#include <vector>

static int64_t ComputeExpectedPatches(int64_t seqLen, int64_t patchLen, int64_t stride)
{
    if (seqLen < patchLen) {
        return 1;
    }
    if (stride == 0 || stride < 0) {
        return 1;
    }
    return (seqLen - patchLen) / stride + 1;
}

static void FillExpectedPatch(const float* rowSrc, float* patchDst, int64_t seqLen, int64_t patchLen,
                              int64_t startIdx, int64_t padMode)
{
    const float padVal = (padMode == 1) ? rowSrc[seqLen - 1] : 0.0F;
    for (int64_t d = 0; d < patchLen; ++d)
    {
        const int64_t srcIdx = startIdx + d;
        patchDst[d] = (srcIdx < seqLen) ? rowSrc[srcIdx] : padVal;
    }
}

static std::vector<float> BuildExpectedZ(const std::vector<float>& xVals, int64_t rows, int64_t seqLen,
                                         int64_t numP, int64_t patchLen, int64_t stride, int64_t padMode)
{
    std::vector<float> expZ(static_cast<size_t>(rows * numP * patchLen), 0.0F);
    for (int64_t row = 0; row < rows; ++row)
    {
        const float* rowSrc = xVals.data() + static_cast<size_t>(row * seqLen);
        for (int64_t pi = 0; pi < numP; ++pi)
        {
            float* patchDst = expZ.data() + static_cast<size_t>((row * numP + pi) * patchLen);
            FillExpectedPatch(rowSrc, patchDst, seqLen, patchLen, pi * stride, padMode);
        }
    }
    return expZ;
}

static void RunCase(opp_smoke::Session& s, int64_t b, int64_t c, int64_t l, int64_t patchLen, int64_t stride,
                    int64_t padMode)
{
    const bool isShort = l < patchLen;
    const int64_t p = ComputeExpectedPatches(l, patchLen, stride);
    std::vector<float> xVals(static_cast<size_t>(b * c * l));
    for (size_t i = 0; i < xVals.size(); ++i)
    {
        xVals[i] = static_cast<float>(i) * 0.5F - 1.0F;
    }
    const std::vector<float> expZ = BuildExpectedZ(xVals, b * c, l, p, patchLen, stride, padMode);
    const std::vector<uint8_t> expMask(static_cast<size_t>(b * c * p), isShort ? 0U : 1U);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* x = s.Tensor<float>({b, c, l}, xVals);
    auto* z = s.Tensor<float>({b, c, p, patchLen});
    auto* mask = s.Tensor<uint8_t>({b, c, p});
    opp_smoke::Check(
        aclnnPatchEmbedOverlapGetWorkspaceSize(x, patchLen, stride, padMode, z, mask, &wsBytes, &executor),
        "aclnnPatchEmbedOverlapGetWorkspaceSize");
    s.Execute(aclnnPatchEmbedOverlap, wsBytes, executor);
    s.Expect<float>(z, expZ, 0.0);
    s.Expect<uint8_t>(mask, expMask, 0.0);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 1, 1, 8, 4, 4, 0);        // direct block copy
    RunCase(s, 1, 1, 2, 4, 2, 1);        // short pad=last
    RunCase(s, 1, 1, 3, 8, 2, 0);        // short pad=zero
    RunCase(s, 2, 1, 10, 4, 3, 0);       // micro overlap
    RunCase(s, 4, 2, 64, 8, 8, 0);       // quad/direct non-overlap
    RunCase(s, 3, 5, 37, 6, 4, 0);       // asymmetric generic
    RunCase(s, 5, 63, 97, 8, 3, 0);      // phased pack non-aligned C
    RunCase(s, 64, 1, 2048, 32, 16, 0);  // aligned balanced overlap
}

int main()
{
    return opp_smoke::Run(Test);
}
