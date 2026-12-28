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
#include <limits>
#include "sliding_window_gather_tiling.h"

TEST(SlidingWindowGatherTilingTest, BasicShapeAndP)
{
    swg_tiling::Params p;
    ASSERT_TRUE(swg_tiling::ValidateAndCompute(10, 1, 4, 3, 1, 20, p));
    EXPECT_EQ(p.p, 3);
    EXPECT_EQ(p.blockDim, 1U);
}

TEST(SlidingWindowGatherTilingTest, DilatedAndEmpty)
{
    swg_tiling::Params p;
    ASSERT_TRUE(swg_tiling::ValidateAndCompute(10, 1, 3, 2, 4, 20, p));
    EXPECT_EQ(p.p, 1);
    ASSERT_TRUE(swg_tiling::ValidateAndCompute(512, 1, 1024, 256, 1, 20, p));
    EXPECT_EQ(p.p, 0);
}

TEST(SlidingWindowGatherTilingTest, InvalidParamsRejected)
{
    swg_tiling::Params p;
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(-1, 1, 4, 1, 1, 20, p));
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(10, 0, 4, 1, 1, 20, p));
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(10, 1, 0, 1, 1, 20, p));
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(10, 1, 8193, 1, 1, 20, p));
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(10, 1, 4, 0, 1, 20, p));
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(10, 1, 4, 1, 0, 20, p));
    EXPECT_FALSE(swg_tiling::ValidateAndCompute(10, 1, 128, 1, 65, 20, p));
}
