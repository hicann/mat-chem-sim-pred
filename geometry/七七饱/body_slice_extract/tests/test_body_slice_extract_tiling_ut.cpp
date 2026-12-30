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

#include <cmath>
#include <cstdint>
#include <limits>

#include "body_slice_extract_tiling.h"

namespace
{

using body_slice_extract::BodySliceTilingPlan;
using body_slice_extract::FloatToRaw16;
using body_slice_extract::kPathBatchStripVreduce;
using body_slice_extract::kPathFullTail;
using body_slice_extract::kPathFullVolume;
using body_slice_extract::kPathGeneral;
using body_slice_extract::kPathSmallAlignedPad;
using body_slice_extract::kPathWideAlignedCrop;
using body_slice_extract::PackPadFillBits;
using body_slice_extract::PlanBodySliceExtract;

TEST(BodySliceExtractTilingTest, RejectsInvalidParameters)
{
    BodySliceTilingPlan plan{};
    EXPECT_FALSE(PlanBodySliceExtract(1, 4, 4, 4, 2, 2, 2, 1, 0.0F, false, 24U, true, nullptr));
    EXPECT_FALSE(PlanBodySliceExtract(0, 4, 4, 4, 2, 2, 2, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_FALSE(PlanBodySliceExtract(1, 0, 4, 4, 2, 2, 2, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_FALSE(PlanBodySliceExtract(1, 4, 4, 4, -1, 2, 2, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_FALSE(PlanBodySliceExtract(1, 4, 4, 4, 2, 2, 2, 2, 0.0F, false, 24U, true, &plan));
}

TEST(BodySliceExtractTilingTest, SelectsExpectedFastPaths)
{
    BodySliceTilingPlan plan{};

    ASSERT_TRUE(PlanBodySliceExtract(1, 2, 2, 4, 2, 4, 8, 0, 3.25F, false, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathSmallAlignedPad);
    EXPECT_EQ(plan.blockDim, 1U);

    ASSERT_TRUE(PlanBodySliceExtract(2, 4, 8, 16, 2, 4, 8, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathBatchStripVreduce);
    EXPECT_EQ(plan.blockDim, 2U);

    ASSERT_TRUE(PlanBodySliceExtract(1, 32, 32, 32, 32, 32, 32, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathFullVolume);
    EXPECT_GE(plan.blockDim, 1U);

    ASSERT_TRUE(PlanBodySliceExtract(2, 32, 32, 32, 16, 32, 32, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathFullTail);
    EXPECT_GE(plan.blockDim, 2U);

    ASSERT_TRUE(PlanBodySliceExtract(1, 16, 32, 64, 16, 16, 32, 1, 0.0F, false, 24U, true, &plan));
    EXPECT_EQ(plan.pathKey, kPathWideAlignedCrop);
    EXPECT_GE(plan.blockDim, 1U);
}

TEST(BodySliceExtractTilingTest, UnalignedPointersRouteToSingleCoreGeneralPath)
{
    BodySliceTilingPlan plan{};
    ASSERT_TRUE(PlanBodySliceExtract(2, 8, 8, 16, 4, 4, 8, 1, 0.0F, false, 24U, false, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneral);
    EXPECT_EQ(plan.blockDim, 1U);
}

TEST(BodySliceExtractTilingTest, Float16PadBitConversionCoversSpecialValues)
{
    EXPECT_EQ(FloatToRaw16(0.0F), 0x0000U);
    EXPECT_EQ(FloatToRaw16(-0.0F), 0x8000U);
    EXPECT_EQ(FloatToRaw16(1.0F), 0x3C00U);
    EXPECT_EQ(FloatToRaw16(-7.5F), 0xC780U);
    EXPECT_EQ(FloatToRaw16(std::numeric_limits<float>::infinity()), 0x7C00U);
    EXPECT_EQ(FloatToRaw16(-std::numeric_limits<float>::infinity()), 0xFC00U);
    EXPECT_NE(FloatToRaw16(std::numeric_limits<float>::quiet_NaN()) & 0x03FFU, 0U);
    EXPECT_EQ(PackPadFillBits(1.0F, true), 0x3C003C00U);
}

}  // namespace
