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
#include "patch_embed_overlap_tiling.h"

TEST(PatchEmbedOverlapTilingTest, BasicAndShortPad)
{
    peo_tiling::Params p;
    ASSERT_TRUE(peo_tiling::ValidateAndCompute(1, 1, 8, 4, 4, "zero", 20, p));
    EXPECT_EQ(p.p, 2);
    EXPECT_EQ(p.maskVal, 1U);
    EXPECT_EQ(p.padLast, 0U);

    ASSERT_TRUE(peo_tiling::ValidateAndCompute(1, 1, 2, 4, 2, "last", 20, p));
    EXPECT_EQ(p.p, 1);
    EXPECT_EQ(p.maskVal, 0U);
    EXPECT_EQ(p.padLast, 1U);
}

TEST(PatchEmbedOverlapTilingTest, RejectsInvalid)
{
    peo_tiling::Params p;
    EXPECT_FALSE(peo_tiling::ValidateAndCompute(0, 1, 8, 4, 2, "zero", 20, p));
    EXPECT_FALSE(peo_tiling::ValidateAndCompute(1, 1, 8, 1, 1, "zero", 20, p));
    EXPECT_FALSE(peo_tiling::ValidateAndCompute(1, 1, 8, 513, 1, "zero", 20, p));
    EXPECT_FALSE(peo_tiling::ValidateAndCompute(1, 1, 8, 4, 5, "zero", 20, p));
    EXPECT_FALSE(peo_tiling::ValidateAndCompute(1, 1, 8, 4, 2, "reflect", 20, p));
}
