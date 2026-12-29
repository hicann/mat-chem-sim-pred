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

#include <limits>

#include "revin_norm_tiling.h"

namespace
{

using namespace revin_norm;

TEST(RevINNormTilingTest, RejectsInvalidArgs)
{
    RevINNormTilingPlan plan{};
    EXPECT_FALSE(PlanRevINNorm(0, 8, 2, 1e-5F, false, 40U, &plan));
    EXPECT_FALSE(PlanRevINNorm(8193, 8, 2, 1e-5F, false, 40U, &plan));
    EXPECT_FALSE(PlanRevINNorm(2, 4097, 2, 1e-5F, false, 40U, &plan));
    EXPECT_FALSE(PlanRevINNorm(2, 8, 65, 1e-5F, false, 40U, &plan));
    EXPECT_FALSE(PlanRevINNorm(2, 8, 2, -1e-5F, false, 40U, &plan));
    EXPECT_FALSE(PlanRevINNorm(2, 8, 2, std::numeric_limits<float>::quiet_NaN(), false, 40U, &plan));
    EXPECT_FALSE(PlanRevINNorm(2, 8, 2, 1e-5F, false, 0U, &plan));
    EXPECT_FALSE(PlanRevINNorm(2, 8, 2, 1e-5F, false, 40U, nullptr));
}

TEST(RevINNormTilingTest, SelectsExpectedPaths)
{
    RevINNormTilingPlan plan{};
    ASSERT_TRUE(PlanRevINNorm(8, 1, 3, 1e-5F, false, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathLen1);
    EXPECT_EQ(plan.blockDim, 1U);

    ASSERT_TRUE(PlanRevINNorm(1024, 512, 1, 1e-5F, false, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathContigC1);
    EXPECT_EQ(plan.blockDim, 24U);

    ASSERT_TRUE(PlanRevINNorm(2, 4096, 64, 1e-5F, false, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathWideC64);
    EXPECT_EQ(plan.blockDim, 2U);

    ASSERT_TRUE(PlanRevINNorm(5, 7, 3, 1e-5F, true, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneral);
    EXPECT_EQ(plan.blockDim, 5U);
    EXPECT_EQ(plan.affine, 1U);
}

}  // namespace
