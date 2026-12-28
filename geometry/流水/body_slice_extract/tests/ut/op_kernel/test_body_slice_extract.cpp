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
#include "body_slice_extract_host.h"
#include "body_slice_extract_tiling.h"

TEST(BodySliceExtractTilingTest, DualKeyDispatch)
{
    BodySliceExtractTiling t{};
    uint32_t grid = 0U;
    uint64_t key = 99ULL;

    ASSERT_TRUE(body_slice_host_plan::BuildPlan(1, 10, 10, 10, 4, 4, 4, false, 0, 0.0F, true, 40, t, grid, key));
    EXPECT_EQ(t.kind, body_slice_host_plan::kTinyVol3DMix);
    EXPECT_EQ(key, body_slice_host_plan::kTilingKeyMix);

    ASSERT_TRUE(body_slice_host_plan::BuildPlan(1, 6, 6, 6, 4, 4, 4, false, 1, -1.0F, true, 40, t, grid, key));
    EXPECT_EQ(t.kind, body_slice_host_plan::kPadOobMix);
    EXPECT_EQ(key, body_slice_host_plan::kTilingKeyMix);

    ASSERT_TRUE(body_slice_host_plan::BuildPlan(2, 16, 16, 16, 8, 16, 16, false, 0, 0.0F, true, 40, t, grid, key));
    EXPECT_EQ(t.kind, body_slice_host_plan::kPlane1D);
    EXPECT_EQ(key, body_slice_host_plan::kTilingKeyAiv);

    ASSERT_TRUE(body_slice_host_plan::BuildPlan(2, 16, 24, 64, 8, 12, 16, false, 0, 0.0F, true, 40, t, grid, key));
    EXPECT_EQ(key, body_slice_host_plan::kTilingKeyAiv);
}

TEST(BodySliceExtractTilingTest, RejectsInvalid)
{
    BodySliceExtractTiling t{};
    uint32_t grid = 0U;
    uint64_t key = 0ULL;
    EXPECT_FALSE(body_slice_host_plan::BuildPlan(0, 10, 10, 10, 4, 4, 4, false, 0, 0.0F, true, 40, t, grid, key));
    EXPECT_FALSE(body_slice_host_plan::BuildPlan(1, 10, 10, 10, 4, 4, 4, false, 2, 0.0F, true, 40, t, grid, key));
    const int32_t rc = aclnnBodySliceExtractDirect(
        nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 4, 4, 2, 2, 2, false, 0, 0.0F, nullptr);
    EXPECT_NE(rc, 0);
}
