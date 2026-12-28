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
#include "neighbor_list_pbc_fixed_k_tiling.h"

TEST(NeighborListPbcFixedKTilingTest, BasicAndBounds)
{
    nl_tiling::Params p;
    ASSERT_TRUE(nl_tiling::ValidateAndCompute(2, 10, 3, 2, 3, 3, 5.0f, 8, 20, p));
    EXPECT_EQ(p.b, 2U);
    EXPECT_EQ(p.n, 10U);
    EXPECT_EQ(p.k, 8U);
}

TEST(NeighborListPbcFixedKTilingTest, RejectsInvalid)
{
    nl_tiling::Params p;
    EXPECT_FALSE(nl_tiling::ValidateAndCompute(1, 10, 2, 1, 3, 3, 5.0f, 8, 20, p));
    EXPECT_FALSE(nl_tiling::ValidateAndCompute(1, 10, 3, 2, 3, 3, 5.0f, 8, 20, p));
    EXPECT_FALSE(nl_tiling::ValidateAndCompute(1, 10, 3, 1, 3, 3, -1.0f, 8, 20, p));
    EXPECT_FALSE(nl_tiling::ValidateAndCompute(1, 10, 3, 1, 3, 3, 5.0f, 129, 20, p));
}
