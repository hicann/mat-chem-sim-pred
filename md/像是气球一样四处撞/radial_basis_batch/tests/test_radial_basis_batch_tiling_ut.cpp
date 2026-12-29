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
#include <limits>

#include "radial_basis_batch_tiling.h"

namespace
{

using radial_basis_batch::PlanRadialBasisBatch;
using radial_basis_batch::RadialBasisTilingPlan;

TEST(RadialBasisBatchTilingTest, PlansValidConfigs)
{
    RadialBasisTilingPlan plan{};
    ASSERT_TRUE(PlanRadialBasisBatch(256, 5.0F, 0.5F, 8, 5, false, 40U, &plan));
    EXPECT_EQ(plan.blockDim, 1U);
    EXPECT_EQ(plan.nb, 8U);

    ASSERT_TRUE(PlanRadialBasisBatch(524288, 8.0F, 0.5F, 16, 4, true, 40U, &plan));
    EXPECT_EQ(plan.blockDim, 24U);
    EXPECT_EQ(plan.isHalf, 1U);
    EXPECT_EQ(plan.pOrder, 4U);
}

TEST(RadialBasisBatchTilingTest, RejectsInvalidArgs)
{
    RadialBasisTilingPlan plan{};
    EXPECT_FALSE(PlanRadialBasisBatch(16, 5.0F, 0.5F, 8, 5, false, 40U, nullptr));
    EXPECT_FALSE(PlanRadialBasisBatch(0, 5.0F, 0.5F, 8, 5, false, 40U, &plan));
    EXPECT_FALSE(PlanRadialBasisBatch(16, 5.0F, 0.5F, 17, 5, false, 40U, &plan));
    EXPECT_FALSE(PlanRadialBasisBatch(16, 5.0F, 0.5F, 8, 3, false, 40U, &plan));
    EXPECT_FALSE(PlanRadialBasisBatch(16, 2.5F, 0.5F, 8, 5, false, 40U, &plan));
    EXPECT_FALSE(PlanRadialBasisBatch(16, 3.0F, 2.1F, 8, 5, false, 40U, &plan));
    EXPECT_FALSE(PlanRadialBasisBatch(16, std::numeric_limits<float>::quiet_NaN(), 0.5F, 8, 5, false, 40U, &plan));
}

}  // namespace
