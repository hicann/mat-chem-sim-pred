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

#include "spherical_harmonics_ylm_tiling.h"

namespace
{

using spherical_harmonics_ylm::PlanSphericalHarmonicsYlm;
using spherical_harmonics_ylm::SphericalHarmonicsTilingPlan;

TEST(SphericalHarmonicsYlmTilingTest, PlansValidConfigs)
{
    SphericalHarmonicsTilingPlan plan{};
    ASSERT_TRUE(PlanSphericalHarmonicsYlm(1, 0, 40U, &plan));
    EXPECT_EQ(plan.outDim, 1U);
    EXPECT_EQ(plan.blockDim, 1U);

    ASSERT_TRUE(PlanSphericalHarmonicsYlm(65536, 4, 40U, &plan));
    EXPECT_EQ(plan.outDim, 25U);
    EXPECT_EQ(plan.blockDim, 24U);
}

TEST(SphericalHarmonicsYlmTilingTest, RejectsInvalidArgs)
{
    SphericalHarmonicsTilingPlan plan{};
    EXPECT_FALSE(PlanSphericalHarmonicsYlm(16, 3, 40U, nullptr));
    EXPECT_FALSE(PlanSphericalHarmonicsYlm(0, 3, 40U, &plan));
    EXPECT_FALSE(PlanSphericalHarmonicsYlm(16, -1, 40U, &plan));
    EXPECT_FALSE(PlanSphericalHarmonicsYlm(16, 5, 40U, &plan));
    EXPECT_FALSE(PlanSphericalHarmonicsYlm(2000000, 4, 40U, &plan));
}

}  // namespace
