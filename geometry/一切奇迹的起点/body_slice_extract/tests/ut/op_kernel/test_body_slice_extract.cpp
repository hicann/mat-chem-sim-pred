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
#include <vector>

#include "acl/acl.h"
#include "body_slice_extract_host.h"
#include "body_slice_extract_tiling.h"

namespace {

TEST(BodySliceExtractTilingTest, SelectsTinyPathForSmallFp32SingleBatch)
{
    const int64_t inDims[3] = {10, 10, 10};
    const int64_t outDims[3] = {4, 4, 4};
    bs_tiling::BsTilingParams plan{};
    ASSERT_TRUE(bs_tiling::BsBuildTilingPlan(1, inDims, outDims, false, false, 0.0F, 24U, plan));
    EXPECT_EQ(plan.dispatchMode, bs_tiling::kBsModeTiny);
    EXPECT_EQ(plan.blockDim, 1U);
    EXPECT_EQ(plan.isPad, 0U);
    EXPECT_EQ(plan.isFp16, 0U);
}

TEST(BodySliceExtractTilingTest, SelectsAlignedBlockPathForLargeCrop)
{
    const int64_t inDims[3] = {256, 256, 256};
    const int64_t outDims[3] = {128, 128, 128};
    bs_tiling::BsTilingParams plan{};
    ASSERT_TRUE(bs_tiling::BsBuildTilingPlan(1, inDims, outDims, false, false, 0.0F, 40U, plan));
    EXPECT_EQ(plan.dispatchMode, bs_tiling::kBsModeBlock);
    EXPECT_EQ(plan.blockDim, bs_tiling::kBsMaxAivCores);
}

TEST(BodySliceExtractTilingTest, SelectsAlignedBlockPathForFp16)
{
    const int64_t inDims[3] = {256, 256, 256};
    const int64_t outDims[3] = {64, 64, 64};
    bs_tiling::BsTilingParams plan{};
    ASSERT_TRUE(bs_tiling::BsBuildTilingPlan(1, inDims, outDims, false, true, 0.0F, 16U, plan));
    EXPECT_EQ(plan.dispatchMode, bs_tiling::kBsModeBlock);
    EXPECT_EQ(plan.blockDim, 16U);
    EXPECT_EQ(plan.isFp16, 1U);
}

TEST(BodySliceExtractTilingTest, SelectsGeneralPathForPadAndUnaligned)
{
    const int64_t inDims[3] = {64, 64, 64};
    const int64_t outDims[3] = {16, 16, 16};
    bs_tiling::BsTilingParams padPlan{};
    ASSERT_TRUE(bs_tiling::BsBuildTilingPlan(2, inDims, outDims, true, false, -1.0F, 24U, padPlan));
    EXPECT_EQ(padPlan.dispatchMode, bs_tiling::kBsModeGeneral);
    EXPECT_EQ(padPlan.blockDim, bs_tiling::kBsMaxAivCores);
    EXPECT_EQ(padPlan.padBits, 0xBF800000U);

    const int64_t unalignedOut[3] = {4, 4, 5};
    bs_tiling::BsTilingParams unalignedPlan{};
    ASSERT_TRUE(bs_tiling::BsBuildTilingPlan(2, inDims, unalignedOut, false, false, 0.0F, 24U, unalignedPlan));
    EXPECT_EQ(unalignedPlan.dispatchMode, bs_tiling::kBsModeGeneral);
    EXPECT_EQ(unalignedPlan.blockDim, 2U);
}

TEST(BodySliceExtractTilingTest, HandlesZeroOutputAndRejectsInvalidDims)
{
    const int64_t inDims[3] = {10, 10, 10};
    const int64_t emptyOut[3] = {0, 4, 4};
    bs_tiling::BsTilingParams emptyPlan{};
    ASSERT_TRUE(bs_tiling::BsBuildTilingPlan(1, inDims, emptyOut, true, false, 0.0F, 8U, emptyPlan));
    EXPECT_EQ(emptyPlan.dispatchMode, bs_tiling::kBsModeNoop);
    EXPECT_EQ(emptyPlan.blockDim, 1U);

    const int64_t negOut[3] = {-1, 4, 4};
    EXPECT_FALSE(bs_tiling::BsBuildTilingPlan(1, inDims, negOut, false, false, 0.0F, 8U, emptyPlan));
    EXPECT_FALSE(bs_tiling::BsBuildTilingPlan(0, inDims, emptyOut, false, false, 0.0F, 8U, emptyPlan));

    const int64_t hugeDims[3] = {1LL << 22, 1LL << 22, 1LL << 22};
    EXPECT_FALSE(bs_tiling::BsBuildTilingPlan(1, hugeDims, emptyOut, false, false, 0.0F, 8U, emptyPlan));
}

TEST(BodySliceExtractTilingTest, ConvertsFloatToHalfAndParsesMode)
{
    EXPECT_EQ(bs_tiling::BsFloatToHalfBits(0.0F), 0x0000U);
    EXPECT_EQ(bs_tiling::BsFloatToHalfBits(-1.0F), 0xBC00U);
    EXPECT_EQ(bs_tiling::BsFloatToHalfBits(1.5F), 0x3E00U);
    EXPECT_EQ(bs_tiling::BsFloatToHalfBits(std::numeric_limits<float>::infinity()), 0x7C00U);
    EXPECT_EQ(bs_tiling::BsEncodePadPattern(-1.0F, true), 0xBC00BC00U);

    bool isPad = false;
    EXPECT_TRUE(bs_tiling::BsParseMode("crop", isPad));
    EXPECT_FALSE(isPad);
    EXPECT_TRUE(bs_tiling::BsParseMode("pad", isPad));
    EXPECT_TRUE(isPad);
    EXPECT_FALSE(bs_tiling::BsParseMode("invalid", isPad));
    EXPECT_FALSE(bs_tiling::BsParseMode(nullptr, isPad));
}

TEST(BodySliceExtractHostTest, RejectsInvalidHostLaunchArguments)
{
    const uint64_t wsBytes = aclnnBodySliceExtractGetWorkspaceSize(1, 10, 10, 10, 4, 4, 4);
    EXPECT_GE(wsBytes, sizeof(bs_tiling::BsTilingParams));
    EXPECT_EQ(wsBytes & 31ULL, 0ULL);

    uint8_t dummy = 0U;
    void* ptr = &dummy;
    EXPECT_EQ(
        aclnnBodySliceExtract(
            nullptr, ptr, ptr, ptr, ptr, 1, 10, 10, 10, 4, 4, 4,
            bs_tiling::kBsDtypeFp32, "crop", 0.0F, ptr, wsBytes, ptr),
        ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(
        aclnnBodySliceExtract(
            ptr, ptr, ptr, ptr, ptr, 1, 10, 10, 10, 4, 4, 4,
            bs_tiling::kBsDtypeFp32, "unknown", 0.0F, ptr, wsBytes, ptr),
        ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(
        aclnnBodySliceExtract(
            ptr, ptr, ptr, ptr, ptr, 1, 10, 10, 10, 4, 4, 4,
            99, "crop", 0.0F, ptr, wsBytes, ptr),
        ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(
        aclnnBodySliceExtract(
            ptr, ptr, ptr, ptr, ptr, 1, 10, 10, 10, 4, 4, 4,
            bs_tiling::kBsDtypeFp32, "crop", 0.0F, ptr, 0U, ptr),
        ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(
        aclnnBodySliceExtract(
            ptr, ptr, ptr, ptr, nullptr, 1, 10, 10, 10, 0, 4, 4,
            bs_tiling::kBsDtypeFp32, "pad", 0.0F, ptr, wsBytes, ptr),
        ACL_SUCCESS);
}

}
