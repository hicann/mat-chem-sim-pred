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
#include "spherical_harmonics_ylm_host.h"
#include "spherical_harmonics_ylm_tiling.h"

TEST(SphericalHarmonicsYlmTilingTest, DegreeDispatch)
{
    SphericalHarmonicsYlmTiling t{};
    uint32_t grid = 0U;
    ASSERT_TRUE(ylm_host_plan::BuildPlan(1, 0, 40, t, grid));
    EXPECT_EQ(t.kind, ylm_host_plan::kDeg0One);
    ASSERT_TRUE(ylm_host_plan::BuildPlan(1, 1, 40, t, grid));
    EXPECT_EQ(t.kind, ylm_host_plan::kDeg1One);
    ASSERT_TRUE(ylm_host_plan::BuildPlan(4096, 3, 40, t, grid));
    EXPECT_EQ(t.kind, ylm_host_plan::kDeg3P896);
    ASSERT_TRUE(ylm_host_plan::BuildPlan(16384, 4, 40, t, grid));
    EXPECT_EQ(t.kind, ylm_host_plan::kDeg4S896);
}

TEST(SphericalHarmonicsYlmTilingTest, RejectsInvalid)
{
    SphericalHarmonicsYlmTiling t{};
    uint32_t grid = 0U;
    EXPECT_FALSE(ylm_host_plan::BuildPlan(0, 1, 40, t, grid));
    EXPECT_FALSE(ylm_host_plan::BuildPlan(16, -1, 40, t, grid));
    EXPECT_FALSE(ylm_host_plan::BuildPlan(16, 5, 40, t, grid));
    EXPECT_NE(aclnnSphericalHarmonicsYlmDirect(nullptr, nullptr, 1, 1, nullptr), 0);
}
