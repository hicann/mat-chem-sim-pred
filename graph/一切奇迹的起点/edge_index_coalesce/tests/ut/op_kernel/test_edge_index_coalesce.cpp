/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "edge_index_coalesce_tiling.h"

namespace {

struct EdgeKeyItem {
    int64_t key;
    int32_t origIdx;
};

void RunHostCoalesce(
    const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
    const std::vector<float>& attr, int32_t attrDim, int64_t numNodes,
    std::vector<int32_t>& outSrc, std::vector<int32_t>& outDst,
    std::vector<float>& outAttr, std::vector<int32_t>& inverse)
{
    int32_t k = static_cast<int32_t>(src.size());
    std::vector<EdgeKeyItem> items(static_cast<size_t>(k));
    for (int32_t i = 0; i < k; ++i) {
        items[static_cast<size_t>(i)] = EdgeKeyItem{
            static_cast<int64_t>(src[static_cast<size_t>(i)]) * numNodes +
            static_cast<int64_t>(dst[static_cast<size_t>(i)]), i};
    }
    std::stable_sort(items.begin(), items.end(), [](const EdgeKeyItem& a, const EdgeKeyItem& b) {
        return a.key < b.key;
    });
    outSrc.clear();
    outDst.clear();
    outAttr.clear();
    inverse.assign(static_cast<size_t>(k), 0);
    if (numNodes == 0 || numNodes < 0) {
        return;
    }
    for (int32_t q = 0; q < k; ++q) {
        bool isNew = (q == 0) || (items[static_cast<size_t>(q)].key != items[static_cast<size_t>(q - 1)].key);
        if (isNew) {
            int64_t key = items[static_cast<size_t>(q)].key;
            int64_t sVal = (numNodes == 0) ? 0 : (key / numNodes);
            int64_t dVal = (numNodes == 0) ? 0 : (key % numNodes);
            outSrc.push_back(static_cast<int32_t>(sVal));
            outDst.push_back(static_cast<int32_t>(dVal));
            for (int32_t j = 0; j < attrDim; ++j) {
                outAttr.push_back(0.0F);
            }
        }
        int32_t g = static_cast<int32_t>(outSrc.size()) - 1;
        int32_t orig = items[static_cast<size_t>(q)].origIdx;
        inverse[static_cast<size_t>(orig)] = g;
        for (int32_t j = 0; j < attrDim; ++j) {
            outAttr[static_cast<size_t>(g * attrDim + j)] += attr[static_cast<size_t>(orig * attrDim + j)];
        }
    }
}

bool CheckSmallRoutes()
{
    EdgeCoalesceTiling cfg{};
    bool ok = ec_plan::PlanEdgeCoalesceTiling(3, 2, 1, 4, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanTinyFixed) && (cfg.blockDim == 1);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(6, 4, 2, 16, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanTinyRaw) && (cfg.blockDim == 1);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(512, 1, 8, 1024, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanKp1Fast) && (cfg.blockDim == 2);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(256, 256, 8, 1024, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanUniqD8) && (cfg.blockDim == 3);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(256, 200, 0, 256, false, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanNoAttr) && (cfg.blockDim == 5);
    return ok;
}

bool CheckWideRoutes()
{
    EdgeCoalesceTiling cfg{};
    bool ok = ec_plan::PlanEdgeCoalesceTiling(512, 256, 16, 1024, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanLocPairs);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(512, 256, 256, 1024, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanNomir) && (cfg.blockDim == 9);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(512, 460, 256, 1024, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanSpecR) && (cfg.blockDim == 12);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(2048, 1024, 32, 262144, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanMirrorZg) && (cfg.blockDim == 16);
    ok = ok && ec_plan::PlanEdgeCoalesceTiling(10000, 5000, 8, 1024, true, 40, cfg);
    ok = ok && (cfg.routeId == ec_plan::kPlanFallback);
    ok = ok && !ec_plan::PlanEdgeCoalesceTiling(3, 2, 1, 0, true, 40, cfg);
    return ok;
}

bool CheckReferenceCase()
{
    std::vector<int32_t> outSrc;
    std::vector<int32_t> outDst;
    std::vector<float> outAttr;
    std::vector<int32_t> inv;
    RunHostCoalesce({0, 0, 3}, {1, 1, 2}, {1.0F, 2.0F, 5.0F}, 1, 4, outSrc, outDst, outAttr, inv);
    bool keysOk = (outSrc == std::vector<int32_t>({0, 3})) && (outDst == std::vector<int32_t>({1, 2}));
    bool invOk = (inv == std::vector<int32_t>({0, 0, 1}));
    bool attrOk = (outAttr.size() == 2U) && (std::fabs(outAttr[0] - 3.0F) < 1e-5F) &&
                  (std::fabs(outAttr[1] - 5.0F) < 1e-5F);
    return keysOk && invOk && attrOk;
}

}

int main()
{
    if (!CheckSmallRoutes() || !CheckWideRoutes() || !CheckReferenceCase()) {
        std::fprintf(stderr, "FAIL: edge_index_coalesce UT\n");
        return 1;
    }
    std::puts("PASS: edge_index_coalesce UT");
    return 0;
}
