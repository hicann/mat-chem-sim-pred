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

#include "bucket_pack_mask_tiling.h"

namespace
{

using bucket_pack_mask::BucketPackMaskTilingPlan;
using bucket_pack_mask::kPathDenseSingle;
using bucket_pack_mask::kPathEmpty;
using bucket_pack_mask::kPathGeneralPack;
using bucket_pack_mask::PlanBucketPackMask;

TEST(BucketPackMaskTilingTest, SelectsExpectedPaths)
{
    BucketPackMaskTilingPlan plan{};
    ASSERT_TRUE(PlanBucketPackMask(128, 0, 8, 0, 0, 4, false, 0.0F, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathEmpty);
    EXPECT_GE(plan.blockDim, 1U);

    ASSERT_TRUE(PlanBucketPackMask(64, 512, 32, 1, 512, 4, false, 0.0F, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathDenseSingle);
    EXPECT_EQ(plan.blockDim, 4U);

    ASSERT_TRUE(PlanBucketPackMask(32, 128, 17, 3, 64, 4, true, -1.5F, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneralPack);
    EXPECT_EQ(plan.blockDim, 1U);
    EXPECT_EQ(plan.isHalf, 1U);
}

TEST(BucketPackMaskTilingTest, RejectsInvalidInputs)
{
    BucketPackMaskTilingPlan plan{};
    EXPECT_FALSE(PlanBucketPackMask(8, 16, 4, 1, 16, 4, false, 0.0F, 40U, nullptr));
    EXPECT_FALSE(PlanBucketPackMask(8, 16, 4, 1, 16, 0, false, 0.0F, 40U, &plan));
    EXPECT_FALSE(PlanBucketPackMask(8, 16, 4, 1, 16, 17, false, 0.0F, 40U, &plan));
    EXPECT_FALSE(PlanBucketPackMask(8, 16, 4, 5, 16, 4, false, 0.0F, 40U, &plan));
    EXPECT_FALSE(PlanBucketPackMask(8, 16, 4, 0, 16, 4, false, 0.0F, 40U, &plan));
    EXPECT_FALSE(PlanBucketPackMask(8, 16, 4, 1, 0, 4, false, 0.0F, 40U, &plan));
}

}  // namespace
