/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "edge_index_coalesce_host.h"
#include "edge_index_coalesce_tiling.h"

TEST(EdgeIndexCoalesceTilingTest, SelectsSpecializedEngines)
{
    EdgeIndexCoalesceTiling t{};
    uint32_t grid = 0U;

    ASSERT_TRUE(coalesce_host_plan::BuildPlan(3, 2, 1, 4, 40, t, grid));
    EXPECT_EQ(t.kind, coalesce_host_plan::kTinyK3);

    ASSERT_TRUE(coalesce_host_plan::BuildPlan(64, 64, 8, 16, 40, t, grid));
    EXPECT_EQ(t.kind, coalesce_host_plan::kUniqueD8);

    ASSERT_TRUE(coalesce_host_plan::BuildPlan(128, 64, 16, 16, 40, t, grid));
    EXPECT_EQ(t.kind, coalesce_host_plan::kLocalPairsD16);

    ASSERT_TRUE(coalesce_host_plan::BuildPlan(37, 25, 5, 9, 40, t, grid));
    EXPECT_EQ(t.kind, coalesce_host_plan::kFallback);
}

TEST(EdgeIndexCoalesceTilingTest, RejectsInvalid)
{
    EdgeIndexCoalesceTiling t{};
    uint32_t grid = 0U;
    EXPECT_FALSE(coalesce_host_plan::BuildPlan(0, 1, 8, 16, 40, t, grid));
    EXPECT_FALSE(coalesce_host_plan::BuildPlan(4, 5, 8, 16, 40, t, grid));
    EXPECT_NE(aclnnEdgeIndexCoalesceDirect(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, 3, 2, 1, 4, nullptr),
              0);
}
