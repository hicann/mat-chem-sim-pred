/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_RAGGED_DENSE_SCATTER_CPU_REFERENCE_H_
#define MATTERGEN_RAGGED_DENSE_SCATTER_CPU_REFERENCE_H_

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mattergen_reference
{

inline size_t CheckedSize(int64_t lhs, int64_t rhs)
{
    if (lhs < 0 || rhs < 0 ||
        (lhs != 0 && static_cast<uint64_t>(rhs) > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(lhs)))
    {
        throw std::invalid_argument("negative or overflowing reference shape");
    }
    return static_cast<size_t>(lhs) * static_cast<size_t>(rhs);
}

template <typename T>
std::vector<T> RaggedDenseScatter(const std::vector<T>& src, const std::vector<int64_t>& idEdge,
                                  const std::vector<int64_t>& idSlot, int64_t numEdges, int64_t kmax, int64_t numCols)
{
    if (idEdge.size() != idSlot.size())
    {
        throw std::invalid_argument("index lengths differ");
    }
    const size_t rows = idEdge.size();
    if (numCols < 0 || (numCols != 0 && rows > std::numeric_limits<size_t>::max() / static_cast<size_t>(numCols)) ||
        src.size() != rows * static_cast<size_t>(numCols))
    {
        throw std::invalid_argument("src shape does not match [T, C]");
    }
    const size_t outputRows = CheckedSize(numEdges, kmax);
    const size_t outputSize = CheckedSize(static_cast<int64_t>(outputRows), numCols);
    if (rows > 0U && (numEdges <= 0 || kmax <= 0))
    {
        throw std::invalid_argument("nonempty src requires a nonempty destination domain");
    }
    std::vector<T> out(outputSize, T{});
    for (size_t row = 0U; row < rows; ++row)
    {
        if (idEdge[row] < 0 || idEdge[row] >= numEdges || idSlot[row] < 0 || idSlot[row] >= kmax)
        {
            throw std::out_of_range("ragged destination index is out of range");
        }
        const size_t dstRow = static_cast<size_t>(idEdge[row] * kmax + idSlot[row]);
        const size_t width = static_cast<size_t>(numCols);
        for (size_t col = 0U; col < width; ++col)
        {
            out[dstRow * width + col] = src[row * width + col];
        }
    }
    return out;
}

}  // namespace mattergen_reference

#endif  // MATTERGEN_RAGGED_DENSE_SCATTER_CPU_REFERENCE_H_
