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

#include "quant_scale_calib_tiling.h"

namespace
{

using quant_scale_calib::kPathGeneral;
using quant_scale_calib::kPathWide64;
using quant_scale_calib::PlanQuantScaleCalib;
using quant_scale_calib::QuantScaleCalibTilingPlan;

TEST(QuantScaleCalibTilingTest, SelectsExpectedPaths)
{
    QuantScaleCalibTilingPlan plan{};
    ASSERT_TRUE(PlanQuantScaleCalib(64, 4096, 0, -128, 127, 99.99F, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathWide64);
    EXPECT_EQ(plan.blockDim, 24U);

    ASSERT_TRUE(PlanQuantScaleCalib(2048, 4, 2, -128, 127, 99.5F, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneral);
    EXPECT_EQ(plan.blockDim, 1U);

    ASSERT_TRUE(PlanQuantScaleCalib(16, 13, 1, -8, 7, 99.99F, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneral);
    EXPECT_EQ(plan.blockDim, 1U);
}

TEST(QuantScaleCalibTilingTest, RejectsInvalidArgs)
{
    QuantScaleCalibTilingPlan plan{};
    EXPECT_FALSE(PlanQuantScaleCalib(16, 4, 0, -128, 127, 99.99F, 40U, nullptr));
    EXPECT_FALSE(PlanQuantScaleCalib(0, 4, 0, -128, 127, 99.99F, 40U, &plan));
    EXPECT_FALSE(PlanQuantScaleCalib(16, 8193, 0, -128, 127, 99.99F, 40U, &plan));
    EXPECT_FALSE(PlanQuantScaleCalib(16, 4, 4, -128, 127, 99.99F, 40U, &plan));
    EXPECT_FALSE(PlanQuantScaleCalib(16, 4, 0, -128, 0, 99.99F, 40U, &plan));
    EXPECT_FALSE(PlanQuantScaleCalib(16, 4, 2, -128, 127, 100.0F, 40U, &plan));
    EXPECT_FALSE(PlanQuantScaleCalib(16, 4, 2, -128, 127, std::numeric_limits<float>::quiet_NaN(), 40U, &plan));
}

}  // namespace
