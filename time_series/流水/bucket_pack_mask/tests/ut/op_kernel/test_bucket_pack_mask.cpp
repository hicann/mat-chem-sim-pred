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
#include "bucket_pack_mask_host.h"
#include "bucket_pack_mask_tiling.h"

TEST(BucketPackMaskTilingTest, SelectsSpecializedEngines)
{
    BucketPackMaskTiling t{};
    uint32_t grid = 0U;
    const int64_t b2[2] = {4, 8};
    const int64_t b1[1] = {8};
    const int64_t b3[3] = {32, 64, 128};

    ASSERT_TRUE(bucket_pack_host_plan::BuildPlan(16, 1, 4, 2, 11, false, b2, 2, 0.0F, 40, t, grid));
    EXPECT_EQ(t.kind, bucket_pack_host_plan::kTwoBktU32);

    ASSERT_TRUE(bucket_pack_host_plan::BuildPlan(16, 8, 4, 1, 16, false, b1, 1, 0.0F, 40, t, grid));
    EXPECT_EQ(t.kind, bucket_pack_host_plan::kIdentSmall);

    ASSERT_TRUE(bucket_pack_host_plan::BuildPlan(245, 16, 6, 3, 135, false, b3, 3, -3.0F, 40, t, grid));
    EXPECT_EQ(t.kind, bucket_pack_host_plan::kFallback);
}

TEST(BucketPackMaskTilingTest, RejectsInvalid)
{
    BucketPackMaskTiling t{};
    uint32_t grid = 0U;
    const int64_t b1[1] = {4};
    EXPECT_FALSE(bucket_pack_host_plan::BuildPlan(0, 1, 4, 1, 4, false, b1, 1, 0.0F, 40, t, grid));
    EXPECT_FALSE(bucket_pack_host_plan::BuildPlan(4, 1, 4, 1, 4, false, nullptr, 0, 0.0F, 40, t, grid));
    EXPECT_NE(aclnnBucketPackMaskDirect(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        4, 1, 1, 1, 4, false, b1, 1, 0.0F, nullptr), 0);
}
