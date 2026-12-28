/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cpu_reference.h"

namespace
{
using mattergen_grd_reference::BitEqual;
using mattergen_grd_reference::GatherRaggedDense;

std::vector<float> Source(int64_t edges, int64_t columns)
{
    std::vector<float> src(static_cast<size_t>(edges * columns));
    for (size_t i = 0U; i < src.size(); ++i)
    {
        src[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.125F;
    }
    if (!src.empty())
    {
        src[0] = -0.0F;
    }
    return src;
}

bool TestSparseAndEmpty()
{
    constexpr int64_t e = 3, k = 4, c = 8;
    const auto src = Source(e, c);
    const std::vector<int64_t> idSrc = {2, 0, 2, 1, 0};
    const std::vector<int64_t> idEdge = {0, 0, 2, 1, 2};
    const std::vector<int64_t> idSlot = {0, 2, 3, 1, 0};
    const auto actual = GatherRaggedDense(src, idSrc, idEdge, idSlot, e, k, c);
    std::vector<float> expected(e * k * c, 0.0F);
    const int64_t destinations[] = {0, 2, 11, 5, 8};
    for (size_t row = 0U; row < idSrc.size(); ++row)
    {
        std::copy_n(src.begin() + idSrc[row] * c, c, expected.begin() + destinations[row] * c);
    }
    if (!BitEqual(actual, expected))
    {
        return false;
    }

    const std::vector<int64_t> empty;
    const auto emptyRows = GatherRaggedDense(Source(2, c), empty, empty, empty, 2, 3, c);
    if (!BitEqual(emptyRows, std::vector<float>(2 * 3 * c, 0.0F)) ||
        !GatherRaggedDense({}, empty, empty, empty, 0, 3, c).empty() ||
        !GatherRaggedDense(Source(3, c), empty, empty, empty, 3, 0, c).empty())
    {
        return false;
    }
    return true;
}

bool TestFullDensityAndTileBoundary()
{
    constexpr int64_t e = 32, k = 32, c = 8;
    const auto src = Source(e, c);
    std::vector<int64_t> idSrc(e * k), idEdge(e * k), idSlot(e * k);
    std::vector<float> expected(e * k * c, 0.0F);
    for (int64_t row = 0; row < e * k; ++row)
    {
        idSrc[row] = row * 13 % e;
        idEdge[row] = row / k;
        idSlot[row] = row % k;
        std::copy_n(src.begin() + idSrc[row] * c, c, expected.begin() + row * c);
    }
    if (!BitEqual(GatherRaggedDense(src, idSrc, idEdge, idSlot, e, k, c), expected))
    {
        return false;
    }

    // C=4096 is the exact one-row/16-KiB UB boundary.
    const std::vector<int64_t> one = {0};
    const auto wide = GatherRaggedDense(Source(1, 4096), one, one, one, 1, 1, 4096);
    return BitEqual(wide, Source(1, 4096));
}

template <typename Function>
bool Throws(Function&& function)
{
    try
    {
        function();
    }
    catch (const std::invalid_argument&)
    {
        return true;
    }
    return false;
}

bool TestInvalidArguments()
{
    constexpr int64_t e = 2, k = 2, c = 8;
    const auto src = Source(e, c);
    const std::vector<int64_t> zero = {0};
    const std::vector<int64_t> one = {1};
    bool ok = true;
    ok &= Throws([&] { (void)GatherRaggedDense(src, zero, zero, zero, -1, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, zero, zero, zero, e, -1, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, zero, zero, zero, e, k, 0); });
    ok &= Throws([&] { (void)GatherRaggedDense(Source(e, 7), zero, zero, zero, e, k, 7); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, zero, zero, zero, e, k, std::numeric_limits<int64_t>::max()); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, {0, 0}, zero, zero, e, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(std::vector<float>(c), zero, zero, zero, e, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, {2}, zero, zero, e, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, zero, {2}, zero, e, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, zero, zero, {2}, e, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, {-1}, zero, zero, e, k, c); });
    ok &= Throws([&] { (void)GatherRaggedDense(src, {0, 1}, {0, 0}, {0, 0}, e, k, c); });
    (void)one;
    return ok;
}
}  // namespace

int main()
{
    if (!TestSparseAndEmpty() || !TestFullDensityAndTileBoundary() || !TestInvalidArguments())
    {
        std::cerr << "MattergenGatherRaggedDense independent CPU reference test FAILED\n";
        return 1;
    }
    std::cout << "MattergenGatherRaggedDense independent CPU reference test PASSED\n";
    return 0;
}
