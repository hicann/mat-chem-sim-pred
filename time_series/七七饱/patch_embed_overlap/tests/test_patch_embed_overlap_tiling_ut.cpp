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

#include "patch_embed_overlap_tiling.h"

namespace
{

using namespace patch_embed_overlap;

TEST(PatchEmbedOverlapTilingTest, RejectsInvalidArgs)
{
    PatchEmbedOverlapTilingPlan plan{};
    EXPECT_FALSE(PlanPatchEmbedOverlap(0, 1, 8, 4, 4, 0, 40U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 65, 8, 4, 4, 0, 40U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 1, 4097, 4, 4, 0, 40U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 1, 8, 1, 1, 0, 40U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 1, 8, 4, 5, 0, 40U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 1, 8, 4, 2, 2, 40U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 1, 8, 4, 2, 0, 0U, &plan));
    EXPECT_FALSE(PlanPatchEmbedOverlap(1, 1, 8, 4, 2, 0, 40U, nullptr));
}

TEST(PatchEmbedOverlapTilingTest, SelectsContiguousFlatPaths)
{
    PatchEmbedOverlapTilingPlan plan{};
    ASSERT_TRUE(PlanPatchEmbedOverlap(1, 1, 8, 4, 4, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathSmallFlat);
    EXPECT_EQ(plan.blockDim, 1U);
    EXPECT_EQ(plan.patches, 2U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(8, 4, 512, 512, 512, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathMidFlat);
    EXPECT_EQ(plan.blockDim, 4U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(16, 8, 1024, 32, 32, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathFlatStream);
    EXPECT_GT(plan.blockDim, 1U);
}

TEST(PatchEmbedOverlapTilingTest, SelectsShortPadAndSmallOverlapPaths)
{
    PatchEmbedOverlapTilingPlan plan{};
    ASSERT_TRUE(PlanPatchEmbedOverlap(1, 1, 3, 8, 2, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathSmallFlat);
    EXPECT_EQ(plan.param1, 3U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(1, 1, 2, 4, 2, 1, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathPadSmall);
    EXPECT_EQ(plan.param0, 1U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(1, 1, 5, 12, 4, 1, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathPadSmall);
    EXPECT_EQ(plan.param0, 2U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(2, 1, 11, 4, 3, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathTinyOverlap);
    EXPECT_EQ(plan.patches, 3U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(2, 1, 64, 8, 1, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathUnitStrideD8);
    EXPECT_EQ(plan.patches, 57U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(3, 5, 37, 6, 4, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathSmallStride4D6);
    EXPECT_EQ(plan.blockDim, 2U);
}

TEST(PatchEmbedOverlapTilingTest, SelectsLargeOverlapAndFallbackPaths)
{
    PatchEmbedOverlapTilingPlan plan{};
    ASSERT_TRUE(PlanPatchEmbedOverlap(512, 8, 336, 16, 8, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathHalfOverlap16S8);
    EXPECT_EQ(plan.patches, 41U);
    EXPECT_EQ(plan.blockDim, 24U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(64, 1, 2048, 32, 16, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathWideOverlap32S16);
    EXPECT_EQ(plan.patches, 127U);
    EXPECT_EQ(plan.blockDim, 20U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(5, 63, 97, 8, 3, 0, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathVredD8S3);
    EXPECT_EQ(plan.patches, 30U);

    ASSERT_TRUE(PlanPatchEmbedOverlap(3, 2, 5, 10, 4, 1, 40U, &plan));
    EXPECT_EQ(plan.pathKey, kPathGeneral);
    EXPECT_EQ(plan.patches, 1U);
}

}  // namespace
