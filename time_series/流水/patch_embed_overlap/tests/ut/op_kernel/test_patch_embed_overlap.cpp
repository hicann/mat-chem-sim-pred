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
#include "patch_embed_overlap_host.h"
#include "patch_embed_overlap_tiling.h"

TEST(PatchEmbedOverlapTilingTest, PatchCountAndRouting)
{
    int64_t p = 0;
    ASSERT_TRUE(peo_host_plan::ComputePatchCount(8, 4, 4, p));
    EXPECT_EQ(p, 2);
    ASSERT_TRUE(peo_host_plan::ComputePatchCount(2, 4, 2, p));
    EXPECT_EQ(p, 1);

    PatchEmbedOverlapTiling t{};
    uint32_t grid = 0U;
    ASSERT_TRUE(peo_host_plan::BuildPlan(1, 1, 8, 4, 4, 0, 40, t, grid));
    EXPECT_EQ(t.kind, static_cast<uint32_t>(peo_planner::RouteKind::kDirectBlk));
    EXPECT_GE(grid, 1U);

    ASSERT_TRUE(peo_host_plan::BuildPlan(1, 1, 2, 4, 2, 1, 40, t, grid));
    EXPECT_EQ(t.kind, static_cast<uint32_t>(peo_planner::RouteKind::kShortPad));

    ASSERT_TRUE(peo_host_plan::BuildPlan(64, 1, 2048, 32, 16, 0, 40, t, grid));
    EXPECT_EQ(t.kind, static_cast<uint32_t>(peo_planner::RouteKind::kBalancedOvl));
}

TEST(PatchEmbedOverlapTilingTest, RejectsInvalid)
{
    PatchEmbedOverlapTiling t{};
    uint32_t grid = 0U;
    EXPECT_FALSE(peo_host_plan::BuildPlan(0, 1, 8, 4, 4, 0, 40, t, grid));
    EXPECT_FALSE(peo_host_plan::BuildPlan(1, 1, 8, 0, 4, 0, 40, t, grid));
    EXPECT_FALSE(peo_host_plan::BuildPlan(1, 1, 8, 4, 0, 0, 40, t, grid));
    EXPECT_FALSE(peo_host_plan::BuildPlan(1, 1, 8, 4, 4, 2, 40, t, grid));
    EXPECT_NE(aclnnPatchEmbedOverlapDirect(nullptr, nullptr, nullptr, 1, 1, 8, 4, 4, 0, nullptr), 0);
}
