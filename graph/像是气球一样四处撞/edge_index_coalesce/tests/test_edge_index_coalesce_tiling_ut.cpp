/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "edge_index_coalesce_tiling.h"

namespace
{

using edge_index_coalesce::EdgeIndexCoalesceTilingPlan;
using edge_index_coalesce::kPathEmpty;
using edge_index_coalesce::kPathLargeGmRadix;
using edge_index_coalesce::kPathSmallInUb;
using edge_index_coalesce::PlanEdgeIndexCoalesce;

TEST(EdgeIndexCoalesceTilingTest, PlansEmptyAndSmallAndLargePaths)
{
    EdgeIndexCoalesceTilingPlan plan{};
    uint64_t ws = 0ULL;
    ASSERT_TRUE(PlanEdgeIndexCoalesce(0, 1, 4, 0, &plan, &ws));
    EXPECT_EQ(plan.pathKey, kPathEmpty);
    EXPECT_EQ(ws, 0ULL);

    ASSERT_TRUE(PlanEdgeIndexCoalesce(500, 16, 1024, 250, &plan, &ws));
    EXPECT_EQ(plan.pathKey, kPathSmallInUb);

    ASSERT_TRUE(PlanEdgeIndexCoalesce(65536, 8, 1048576, 65536, &plan, &ws));
    EXPECT_EQ(plan.pathKey, kPathLargeGmRadix);
    EXPECT_GE(ws, static_cast<uint64_t>(65536 * 6 * 4));
}

TEST(EdgeIndexCoalesceTilingTest, RejectsInvalidParameters)
{
    EdgeIndexCoalesceTilingPlan plan{};
    uint64_t ws = 0ULL;
    EXPECT_FALSE(PlanEdgeIndexCoalesce(-1, 1, 4, 0, &plan, &ws));
    EXPECT_FALSE(PlanEdgeIndexCoalesce(10, 1, 0, 5, &plan, &ws));
    EXPECT_FALSE(PlanEdgeIndexCoalesce(10, 1, 4, 11, &plan, &ws));
    EXPECT_FALSE(PlanEdgeIndexCoalesce(0, 1, 4, 1, &plan, &ws));
}

}  // namespace
