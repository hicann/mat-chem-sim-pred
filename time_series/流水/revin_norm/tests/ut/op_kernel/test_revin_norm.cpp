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
#include "revin_norm_host.h"
#include "revin_norm_tiling.h"

TEST(RevINNormTilingTest, RoutingMixAndAiv)
{
    RevINNormTiling t{};
    uint32_t grid = 0U;
    uint64_t key = 0ULL;

    ASSERT_TRUE(revin_host_plan::BuildPlan(1, 2, 1, 1e-5F, false, 40, t, grid, key));
    EXPECT_EQ(t.tag, 10U);
    EXPECT_EQ(key, revin_host_plan::kTilingKeyMix);

    ASSERT_TRUE(revin_host_plan::BuildPlan(8, 512, 4, 1e-5F, false, 40, t, grid, key));
    EXPECT_EQ(t.tag, 12U);
    EXPECT_EQ(key, revin_host_plan::kTilingKeyMix);

    ASSERT_TRUE(revin_host_plan::BuildPlan(4096, 3, 2, 1e-5F, false, 40, t, grid, key));
    EXPECT_EQ(t.tag, 20U);
    EXPECT_EQ(key, revin_host_plan::kTilingKeyAiv);

    ASSERT_TRUE(revin_host_plan::BuildPlan(2, 4096, 64, 1e-5F, false, 40, t, grid, key));
    EXPECT_EQ(t.tag, 22U);
    EXPECT_EQ(key, revin_host_plan::kTilingKeyAiv);
}

TEST(RevINNormTilingTest, RejectsInvalid)
{
    RevINNormTiling t{};
    uint32_t grid = 0U;
    uint64_t key = 0ULL;
    EXPECT_FALSE(revin_host_plan::BuildPlan(0, 2, 1, 1e-5F, false, 40, t, grid, key));
    EXPECT_FALSE(revin_host_plan::BuildPlan(1, 2, 1, -1.0F, false, 40, t, grid, key));
    EXPECT_FALSE(revin_host_plan::BuildPlan(70000, 2, 1, 1e-5F, false, 40, t, grid, key));
    EXPECT_NE(
        aclnnRevINNormDirect(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 2, 1, 1e-5F, false, nullptr),
        0);
}
