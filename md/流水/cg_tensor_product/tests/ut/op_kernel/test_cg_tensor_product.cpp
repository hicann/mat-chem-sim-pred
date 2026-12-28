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
#include "cg_tensor_product_host.h"
#include "cg_tensor_product_tiling.h"

TEST(CgTensorProductTilingTest, SelectsAllTiers)
{
    CgTensorProductTiling t{};
    uint32_t grid = 0U;
    size_t ws = 0U;

    ASSERT_TRUE(cgtp_host_plan::BuildPlan(1, 1, 1, 1, 1, 1, 0, 0, 20, t, grid, ws));
    EXPECT_EQ(t.tier, cgtp_host_plan::kTierScalarOne);
    EXPECT_EQ(ws, 0U);

    ASSERT_TRUE(cgtp_host_plan::BuildPlan(1, 3, 1, 1, 3, 3, 1, 0, 20, t, grid, ws));
    EXPECT_EQ(t.tier, cgtp_host_plan::kTierRowOneW2Eq1);

    ASSERT_TRUE(cgtp_host_plan::BuildPlan(1, 3, 3, 2, 5, 6, 1, 1, 20, t, grid, ws));
    EXPECT_EQ(t.tier, cgtp_host_plan::kTierRowOneK9);

    ASSERT_TRUE(cgtp_host_plan::BuildPlan(64, 3, 3, 4, 5, 9, 1, 1, 20, t, grid, ws));
    EXPECT_EQ(t.tier, cgtp_host_plan::kTierVbrcb3x3);

    ASSERT_TRUE(cgtp_host_plan::BuildPlan(2048, 5, 5, 4, 5, 9, 2, 2, 20, t, grid, ws));
    EXPECT_EQ(t.tier, cgtp_host_plan::kTierCube5Mad);
    EXPECT_GT(ws, 0U);
}

TEST(CgTensorProductTilingTest, RejectsInvalid)
{
    CgTensorProductTiling t{};
    uint32_t grid = 0U;
    size_t ws = 0U;
    EXPECT_FALSE(cgtp_host_plan::BuildPlan(0, 3, 3, 1, 3, 3, 1, 1, 20, t, grid, ws));
    EXPECT_FALSE(cgtp_host_plan::BuildPlan(16, 3, 3, 0, 3, 3, 1, 1, 20, t, grid, ws));
    EXPECT_NE(
        aclnnCgTensorProductDirect(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1, 1, 1, 1, 0, 0, nullptr), 0);
}
