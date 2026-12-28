/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_bucket_pack_mask.h"
#include "../../../../common/inc/opp_smoke.h"

#include <algorithm>
#include <cstdint>
#include <vector>

struct ExpectedPack
{
    int64_t ng = 0;
    int64_t cap = 0;
    std::vector<float> packed;
    std::vector<uint8_t> mask;
    std::vector<int32_t> inv;
    std::vector<int32_t> caps;
};

static int64_t FindBucketIdx(int32_t len, const std::vector<int64_t>& boundaries)
{
    if (len == 0)
    {
        return -1;
    }
    for (size_t k = 0; k < boundaries.size(); ++k)
    {
        if (len <= boundaries[k])
        {
            return static_cast<int64_t>(k);
        }
    }
    return -1;
}

static size_t LookupGroupPos(const std::vector<int64_t>& used, int64_t bucketId)
{
    return static_cast<size_t>(std::lower_bound(used.begin(), used.end(), bucketId) - used.begin());
}

static void ComputeGroupPlan(const std::vector<int32_t>& lens, const std::vector<int64_t>& boundaries,
                             std::vector<int64_t>& groupIds, std::vector<int64_t>& used, ExpectedPack& exp)
{
    const size_t b = lens.size();
    groupIds.assign(b, -1);
    for (size_t i = 0; i < b; ++i)
    {
        groupIds[i] = FindBucketIdx(lens[i], boundaries);
        if (groupIds[i] >= 0)
        {
            used.push_back(groupIds[i]);
        }
    }
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    exp.ng = static_cast<int64_t>(used.size());
    exp.caps.assign(static_cast<size_t>(exp.ng), 0);
    for (size_t i = 0; i < b; ++i)
    {
        if (groupIds[i] >= 0)
        {
            exp.caps[LookupGroupPos(used, groupIds[i])] += lens[i];
        }
    }
    exp.cap = 0;
    for (int32_t v : exp.caps)
    {
        exp.cap = std::max<int64_t>(exp.cap, v);
    }
}

static ExpectedPack BuildExpectedPack(const std::vector<float>& seqs, const std::vector<int32_t>& offsets,
                                      const std::vector<int32_t>& lens, int64_t c,
                                      const std::vector<int64_t>& boundaries, float padVal)
{
    ExpectedPack exp{};
    std::vector<int64_t> groupIds;
    std::vector<int64_t> used;
    ComputeGroupPlan(lens, boundaries, groupIds, used, exp);
    exp.packed.assign(static_cast<size_t>(exp.ng * exp.cap * c), padVal);
    exp.mask.assign(static_cast<size_t>(exp.ng * exp.cap), 0U);
    exp.inv.assign(lens.size(), -1);
    std::vector<int64_t> row(static_cast<size_t>(exp.ng), 0);
    for (size_t i = 0; i < lens.size(); ++i)
    {
        if (groupIds[i] < 0)
        {
            continue;
        }
        const int64_t j = static_cast<int64_t>(LookupGroupPos(used, groupIds[i]));
        const int64_t r0 = row[static_cast<size_t>(j)];
        const int64_t n = lens[i];
        for (int64_t r = 0; r < n; ++r)
        {
            const int64_t dstRow = j * exp.cap + r0 + r;
            exp.mask[static_cast<size_t>(dstRow)] = 1U;
            for (int64_t ci = 0; ci < c; ++ci)
            {
                const size_t srcIdx = static_cast<size_t>((offsets[i] + r) * c + ci);
                exp.packed[static_cast<size_t>(dstRow * c + ci)] = seqs[srcIdx];
            }
        }
        exp.inv[i] = static_cast<int32_t>(j * exp.cap + r0);
        row[static_cast<size_t>(j)] = r0 + n;
    }
    return exp;
}

static void RunCase(opp_smoke::Session& s, const std::vector<int32_t>& lens, int64_t c,
                    const std::vector<int64_t>& boundaries, float padVal)
{
    const int64_t b = static_cast<int64_t>(lens.size());
    std::vector<int32_t> offsets(static_cast<size_t>(b + 1), 0);
    for (size_t i = 0; i < lens.size(); ++i)
    {
        offsets[i + 1] = offsets[i] + lens[i];
    }
    const int64_t nrows = offsets.back();
    std::vector<float> seqs(static_cast<size_t>(nrows * c));
    for (size_t i = 0; i < seqs.size(); ++i)
    {
        seqs[i] = static_cast<float>(i + 1) * 0.25F;
    }
    const ExpectedPack exp = BuildExpectedPack(seqs, offsets, lens, c, boundaries, padVal);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* tSeqs = s.Tensor<float>({nrows, c}, seqs);
    auto* tOff = s.Tensor<int32_t>({b + 1}, offsets);
    auto* tPacked = s.Tensor<float>({exp.ng, exp.cap, c});
    auto* tMask = s.Tensor<uint8_t>({exp.ng, exp.cap});
    auto* tInv = s.Tensor<int32_t>({b});
    auto* tCaps = s.Tensor<int32_t>({exp.ng});
    aclIntArray* bArr = aclCreateIntArray(boundaries.data(), boundaries.size());
    opp_smoke::Check(
        aclnnBucketPackMaskGetWorkspaceSize(tSeqs, tOff, bArr, static_cast<double>(padVal), exp.ng, exp.cap,
                                            tPacked, tMask, tInv, tCaps, &wsBytes, &executor),
        "aclnnBucketPackMaskGetWorkspaceSize");
    aclDestroyIntArray(bArr);
    s.Execute(aclnnBucketPackMask, wsBytes, executor);
    s.Expect<float>(tPacked, exp.packed, 0.0);
    s.Expect<uint8_t>(tMask, exp.mask);
    s.Expect<int32_t>(tInv, exp.inv);
    s.Expect<int32_t>(tCaps, exp.caps);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, {3, 5, 2, 6}, 1, {4, 8}, -1.5F);               // pack_two_bkt_u32
    RunCase(s, {4, 4, 4, 4}, 8, {8}, 0.0F);                   // pack_ident_small
    RunCase(s, {2, 10, 3, 0}, 4, {4}, -2.0F);                 // pack_one_drop_u32 (drops len=10, len=0)
    RunCase(s, {2, 5, 9, 3, 6, 10}, 4, {4, 8, 12}, 9.25F);    // pack_multi_bkt_u32
    RunCase(s, {17, 33, 65, 12, 48, 70}, 16, {32, 64, 128}, -3.0F);  // pack_generic_fallback
}

int main()
{
    return opp_smoke::Run(Test);
}
