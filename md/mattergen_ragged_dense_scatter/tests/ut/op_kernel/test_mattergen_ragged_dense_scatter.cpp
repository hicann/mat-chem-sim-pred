/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../../cpu_reference.h"

namespace
{
using mattergen_reference::RaggedDenseScatter;

bool Expect(bool condition, const char* message)
{
    if (!condition) std::cerr << message << '\n';
    return condition;
}

template <typename Exception, typename Fn>
bool Throws(Fn&& fn)
{
    try
    {
        fn();
    }
    catch (const Exception&)
    {
        return true;
    }
    catch (...)
    {
        return false;
    }
    return false;
}

bool TestSparseAndRuns()
{
    const std::vector<float> src{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int64_t> edge{0, 1, 0, 1};
    const std::vector<int64_t> slot{0, 2, 2, 1};
    const auto actual = RaggedDenseScatter(src, edge, slot, 2, 3, 2);
    const std::vector<float> expected{1, 2, 0, 0, 5, 6, 0, 0, 7, 8, 3, 4};
    return Expect(actual == expected, "sparse scatter reference mismatch");
}

bool TestEmptyAndBoundaries()
{
    const std::vector<int64_t> none;
    bool ok = Expect(RaggedDenseScatter<float>({}, none, none, 2, 2, 3) == std::vector<float>(12, 0.0F),
                     "empty T must produce zeros");
    ok &= Expect(RaggedDenseScatter<float>({}, none, none, 0, 4, 3).empty(), "E=0 must be empty");
    ok &= Expect(RaggedDenseScatter<float>({}, none, none, 4, 0, 3).empty(), "K=0 must be empty");
    ok &= Expect(RaggedDenseScatter<float>({}, none, none, 4, 2, 0).empty(), "C=0 must be empty");
    const std::vector<int64_t> edge{0, 0, 0};
    const std::vector<int64_t> slot{0, 1, 2};
    const std::vector<float> full{2, 4, 8};
    ok &= Expect(RaggedDenseScatter(full, edge, slot, 1, 3, 1) == full, "full-density boundary mismatch");
    const std::vector<int64_t> kOne{0, 1};
    ok &= Expect(RaggedDenseScatter(std::vector<float>{2, 4}, kOne, std::vector<int64_t>{0, 0}, 2, 1, 1) ==
                     std::vector<float>({2, 4}),
                 "kmax=1 boundary mismatch");
    return ok;
}

bool TestBitCopyAndNonContiguousMaterialization()
{
    const std::vector<uint16_t> bits{0x0001U, 0x8000U, 0x7fc1U, 0xffffU};
    const auto bitOut = RaggedDenseScatter(bits, {0, 0}, {0, 2}, 1, 3, 2);
    const std::vector<uint16_t> bitExpected{0x0001U, 0x8000U, 0U, 0U, 0x7fc1U, 0xffffU};
    bool ok = Expect(bitOut == bitExpected, "16-bit values must be copied without conversion");

    const std::vector<float> strided{10, 11, 90, 90, 12, 13, 91, 91, 20, 21, 92, 92};
    std::vector<float> packed;
    for (size_t row = 0U; row < 3U; ++row)
    {
        packed.push_back(strided[row * 4U]);
        packed.push_back(strided[row * 4U + 1U]);
    }
    const auto actual = RaggedDenseScatter(packed, {0, 1, 0}, {0, 0, 1}, 2, 2, 2);
    const std::vector<float> expected{10, 11, 20, 21, 12, 13, 0, 0};
    ok &= Expect(actual == expected, "materialized non-contiguous input mismatch");
    return ok;
}

bool TestInvalidArguments()
{
    bool ok = Expect(Throws<std::invalid_argument>([] { RaggedDenseScatter<float>({1}, {0}, {}, 1, 1, 1); }),
                     "index length mismatch was not rejected");
    ok &= Expect(Throws<std::invalid_argument>([] { RaggedDenseScatter<float>({1}, {0}, {0}, 1, 1, 2); }),
                 "src shape mismatch was not rejected");
    ok &= Expect(Throws<std::invalid_argument>([] { RaggedDenseScatter<float>({1}, {0}, {0}, -1, 1, 1); }),
                 "negative num_edges was not rejected");
    ok &= Expect(Throws<std::invalid_argument>([] { RaggedDenseScatter<float>({1}, {0}, {0}, 0, 1, 1); }),
                 "nonempty src with E=0 was not rejected");
    ok &= Expect(Throws<std::out_of_range>([] { RaggedDenseScatter<float>({1}, {1}, {0}, 1, 1, 1); }),
                 "out-of-range edge was not rejected");
    ok &= Expect(Throws<std::out_of_range>([] { RaggedDenseScatter<float>({1}, {0}, {-1}, 1, 1, 1); }),
                 "negative slot was not rejected");
    return ok;
}
}  // namespace

int main()
{
    const bool ok = TestSparseAndRuns() && TestEmptyAndBoundaries() && TestBitCopyAndNonContiguousMaterialization() &&
                    TestInvalidArguments();
    std::cout << "MattergenRaggedDenseScatter independent CPU reference CTest " << (ok ? "PASSED" : "FAILED") << '\n';
    return ok ? 0 : 1;
}
