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
#include <cstdint>
#include <limits>
#include "sliding_window_gather_host.h"
#include "sliding_window_gather_tiling.h"

TEST(SlidingWindowGatherTilingTest, WindowCountBasicAndZero)
{
    int64_t p = -1;
    ASSERT_TRUE(swg_tiling::ComputeWindowCount(10, 4, 3, 1, p));
    EXPECT_EQ(p, 3);

    ASSERT_TRUE(swg_tiling::ComputeWindowCount(10, 3, 2, 4, p));
    EXPECT_EQ(p, 1);

    ASSERT_TRUE(swg_tiling::ComputeWindowCount(512, 1024, 256, 1, p));
    EXPECT_EQ(p, 0);
}

TEST(SlidingWindowGatherTilingTest, DispatchSelectsOptimizedEngines)
{
    swg_tiling::LaunchPlan plan;
    ASSERT_TRUE(swg_tiling::BuildLaunchPlan(20, 2, 4, 4, 1, 0U, 40, true, plan));
    EXPECT_EQ(plan.tiling.mode, swg_tiling::kModeMixCopy);
    EXPECT_EQ(plan.tilingKey, swg_tiling::kTilingKeyMix);

    ASSERT_TRUE(swg_tiling::BuildLaunchPlan(10, 1, 4, 3, 1, 0U, 40, true, plan));
    EXPECT_EQ(plan.tiling.mode, swg_tiling::kModeMixGather1D);
    EXPECT_EQ(plan.tilingKey, swg_tiling::kTilingKeyMix);

    ASSERT_TRUE(swg_tiling::BuildLaunchPlan(100000, 1, 8192, 8192, 1, 0U, 40, true, plan));
    EXPECT_EQ(plan.tiling.mode, swg_tiling::kModeAivContig1Shot);
    EXPECT_EQ(plan.tilingKey, swg_tiling::kTilingKeyAiv);

    ASSERT_TRUE(swg_tiling::BuildLaunchPlan(1000000, 1, 1024, 256, 1, 0U, 40, true, plan));
    EXPECT_EQ(plan.tiling.mode, swg_tiling::kModeAivOv4xDbuf8);
    EXPECT_EQ(plan.tilingKey, swg_tiling::kTilingKeyAiv);

    ASSERT_TRUE(swg_tiling::BuildLaunchPlan(100000, 64, 256, 128, 1, 0U, 40, true, plan));
    EXPECT_EQ(plan.tiling.mode, swg_tiling::kModeAivHov32k);
    EXPECT_EQ(plan.tilingKey, swg_tiling::kTilingKeyAiv);
}

TEST(SlidingWindowGatherTilingTest, RejectsInvalidAndOverflow)
{
    int64_t p = 0;
    EXPECT_FALSE(swg_tiling::ComputeWindowCount(0, 4, 1, 1, p));
    EXPECT_FALSE(swg_tiling::ComputeWindowCount(10, 0, 1, 1, p));
    EXPECT_FALSE(swg_tiling::ComputeWindowCount(10, 4, 0, 1, p));
    EXPECT_FALSE(swg_tiling::ComputeWindowCount(10, 4, 1, 0, p));
    EXPECT_FALSE(swg_tiling::ComputeWindowCount(10, std::numeric_limits<int64_t>::max(), 1, 2, p));

    swg_tiling::LaunchPlan plan;
    EXPECT_FALSE(swg_tiling::BuildLaunchPlan(10, 1, 4, 1, 1, 2U, 40, true, plan));
    EXPECT_NE(aclnnSlidingWindowGatherDirect(nullptr, nullptr, nullptr, 10, 1, 4, 1, 1, 0U, nullptr), 0);
}
