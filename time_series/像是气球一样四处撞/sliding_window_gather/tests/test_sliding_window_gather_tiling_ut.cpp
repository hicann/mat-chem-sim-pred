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

#include <cstdint>

#include "sliding_window_gather_tiling.h"

namespace
{

using sliding_window_gather::ComputeWindowCount;
using sliding_window_gather::kPathGapVcopy;
using sliding_window_gather::kPathGatherC1Tiny;
using sliding_window_gather::kPathGeneric;
using sliding_window_gather::kPathLinearAligned;
using sliding_window_gather::kPathLinearTiny;
using sliding_window_gather::kPathOverlap2Med;
using sliding_window_gather::kPathOverlap2WideRing;
using sliding_window_gather::kPathOverlap4Big;
using sliding_window_gather::PlanSlidingWindowGather;
using sliding_window_gather::SlidingWindowTilingPlan;

TEST(SlidingWindowGatherTilingTest, ComputesWindowCountAndRejectsInvalidParams)
{
    int64_t p = -1;
    ASSERT_TRUE(ComputeWindowCount(10, 1, 4, 3, 1, &p));
    EXPECT_EQ(p, 3);
    ASSERT_TRUE(ComputeWindowCount(10, 1, 3, 2, 4, &p));
    EXPECT_EQ(p, 1);
    ASSERT_TRUE(ComputeWindowCount(512, 1, 1024, 256, 1, &p));
    EXPECT_EQ(p, 0);

    EXPECT_FALSE(ComputeWindowCount(10, 1, 3, 2, 4, nullptr));
    EXPECT_FALSE(ComputeWindowCount(10, 0, 3, 1, 1, &p));
    EXPECT_FALSE(ComputeWindowCount(10, 1, 2, 1, 65, &p));
    EXPECT_FALSE(ComputeWindowCount(1000000, 64, 8192, 1, 1, &p));
}

TEST(SlidingWindowGatherTilingTest, SelectsExpectedFastPaths)
{
    SlidingWindowTilingPlan plan{};

    ASSERT_TRUE(PlanSlidingWindowGather(20, 2, 4, 4, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathLinearTiny);

    ASSERT_TRUE(PlanSlidingWindowGather(16384, 1, 1024, 1024, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathLinearAligned);

    ASSERT_TRUE(PlanSlidingWindowGather(10, 1, 4, 3, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathGatherC1Tiny);

    ASSERT_TRUE(PlanSlidingWindowGather(1000, 1, 8, 16, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathGapVcopy);

    ASSERT_TRUE(PlanSlidingWindowGather(1024, 4, 32, 16, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathOverlap2Med);

    ASSERT_TRUE(PlanSlidingWindowGather(4096, 64, 256, 128, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathOverlap2WideRing);

    ASSERT_TRUE(PlanSlidingWindowGather(4096, 1, 256, 64, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathOverlap4Big);

    ASSERT_TRUE(PlanSlidingWindowGather(1000, 13, 64, 32, 1, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathOverlap2Med);

    ASSERT_TRUE(PlanSlidingWindowGather(200, 3, 5, 2, 3, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneric);
}

}  // namespace
