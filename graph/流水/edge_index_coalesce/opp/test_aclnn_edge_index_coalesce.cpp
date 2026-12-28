/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_edge_index_coalesce.h"
#include "../../../../common/inc/opp_smoke.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct CoalesceRefOut
{
    int64_t kp = 0;
    std::vector<int32_t> outSrc;
    std::vector<int32_t> outDst;
    std::vector<float> outAttr;
    std::vector<int32_t> inv;
};

static CoalesceRefOut BuildCoalesceRef(const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
                                       const std::vector<float>& attr, int64_t d, int64_t numNodes)
{
    CoalesceRefOut ref{};
    if (numNodes == 0 || numNodes < 0)
    {
        return ref;
    }
    const int64_t k = static_cast<int64_t>(src.size());
    std::vector<int64_t> keys(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i)
    {
        keys[static_cast<size_t>(i)] = static_cast<int64_t>(src[static_cast<size_t>(i)]) * numNodes +
                                       static_cast<int64_t>(dst[static_cast<size_t>(i)]);
    }
    std::vector<int64_t> uniq = keys;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    ref.kp = static_cast<int64_t>(uniq.size());
    ref.outSrc.resize(static_cast<size_t>(ref.kp));
    ref.outDst.resize(static_cast<size_t>(ref.kp));
    ref.outAttr.assign(static_cast<size_t>(ref.kp * d), 0.0F);
    ref.inv.resize(static_cast<size_t>(k));
    for (int64_t u = 0; u < ref.kp; ++u)
    {
        ref.outSrc[static_cast<size_t>(u)] = static_cast<int32_t>(uniq[static_cast<size_t>(u)] / numNodes);
        ref.outDst[static_cast<size_t>(u)] = static_cast<int32_t>(uniq[static_cast<size_t>(u)] % numNodes);
    }
    for (int64_t i = 0; i < k; ++i)
    {
        const auto it = std::lower_bound(uniq.begin(), uniq.end(), keys[static_cast<size_t>(i)]);
        const int64_t pos = static_cast<int64_t>(it - uniq.begin());
        ref.inv[static_cast<size_t>(i)] = static_cast<int32_t>(pos);
        for (int64_t c = 0; c < d; ++c)
        {
            ref.outAttr[static_cast<size_t>(pos * d + c)] += attr[static_cast<size_t>(i * d + c)];
        }
    }
    return ref;
}

static void RunCase(opp_smoke::Session& s, const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
                    int64_t d, int64_t numNodes, double atol = 1e-4)
{
    const int64_t k = static_cast<int64_t>(src.size());
    std::vector<float> attr(static_cast<size_t>(k * d));
    for (size_t i = 0; i < attr.size(); ++i)
    {
        attr[i] = static_cast<float>(std::sin(i * 0.19 + 0.3));
    }
    const CoalesceRefOut ref = BuildCoalesceRef(src, dst, attr, d, numNodes);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* tSrc = s.Tensor<int32_t>({k}, src);
    auto* tDst = s.Tensor<int32_t>({k}, dst);
    auto* tAttr = s.Tensor<float>({k, d}, attr);
    auto* tOutSrc = s.Tensor<int32_t>({ref.kp});
    auto* tOutDst = s.Tensor<int32_t>({ref.kp});
    auto* tOutAttr = s.Tensor<float>({ref.kp, d});
    auto* tInv = s.Tensor<int32_t>({k});

    opp_smoke::Check(
        aclnnEdgeIndexCoalesceGetWorkspaceSize(tSrc, tDst, tAttr, numNodes, ref.kp,
                                               tOutSrc, tOutDst, tOutAttr, tInv, &wsBytes, &executor),
        "aclnnEdgeIndexCoalesceGetWorkspaceSize");
    s.Execute(aclnnEdgeIndexCoalesce, wsBytes, executor);
    s.Expect<int32_t>(tOutSrc, ref.outSrc);
    s.Expect<int32_t>(tOutDst, ref.outDst);
    s.Expect<float>(tOutAttr, ref.outAttr, atol);
    s.Expect<int32_t>(tInv, ref.inv);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, {2, 0, 2}, {1, 3, 1}, 1, 4);
    std::vector<int32_t> src(64);
    std::vector<int32_t> dst(64);
    for (int i = 0; i < 64; ++i) { src[i] = (63 - i) / 8; dst[i] = (63 - i) % 8; }
    RunCase(s, src, dst, 8, 16);
    for (int i = 0; i < 64; ++i)
    {
        int idx = (i < 58) ? i : (i - 58);
        src[i] = idx / 8;
        dst[i] = idx % 8;
    }
    RunCase(s, src, dst, 8, 16);
    std::vector<int32_t> pSrc(128);
    std::vector<int32_t> pDst(128);
    for (int i = 0; i < 64; ++i)
    {
        pSrc[2 * i] = i / 8;
        pSrc[2 * i + 1] = i / 8;
        pDst[2 * i] = i % 8;
        pDst[2 * i + 1] = i % 8;
    }
    RunCase(s, pSrc, pDst, 16, 16);
    std::vector<int32_t> fSrc(37);
    std::vector<int32_t> fDst(37);
    for (int i = 0; i < 37; ++i) { fSrc[i] = (i * 5) % 9; fDst[i] = (i * 7) % 9; }
    RunCase(s, fSrc, fDst, 5, 9);
}

int main()
{
    return opp_smoke::Run(Test);
}
