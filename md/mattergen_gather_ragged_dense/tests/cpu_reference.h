/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GATHER_RAGGED_DENSE_CPU_REFERENCE_H_
#define MATTERGEN_GATHER_RAGGED_DENSE_CPU_REFERENCE_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mattergen_grd_reference
{

inline int64_t CheckedProduct(int64_t lhs, int64_t rhs)
{
    if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs))
    {
        throw std::invalid_argument("shape product overflow");
    }
    return lhs * rhs;
}

// Independent, serial CPU implementation. It intentionally validates device
// index values, which the asynchronous NPU API instead requires as a caller contract.
inline std::vector<float> GatherRaggedDense(const std::vector<float>& src, const std::vector<int64_t>& idSrc,
                                            const std::vector<int64_t>& idEdge, const std::vector<int64_t>& idSlot,
                                            int64_t numEdges, int64_t kmax, int64_t numCols)
{
    if (numEdges < 0 || kmax < 0 || numCols <= 0 || numCols % 8 != 0 || numCols > 16384 / 4)
    {
        throw std::invalid_argument("invalid num_edges/kmax/C contract");
    }
    const int64_t srcElements = CheckedProduct(numEdges, numCols);
    const int64_t outputSlots = CheckedProduct(numEdges, kmax);
    const int64_t outputElements = CheckedProduct(outputSlots, numCols);
    if (src.size() != static_cast<size_t>(srcElements) || idEdge.size() != idSrc.size() ||
        idSlot.size() != idSrc.size() ||
        static_cast<uint64_t>(outputElements) >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float)))
    {
        throw std::invalid_argument("inconsistent input or output shape");
    }

    std::vector<float> out(static_cast<size_t>(outputElements), 0.0F);
    std::vector<bool> seen(static_cast<size_t>(outputSlots), false);
    for (size_t row = 0U; row < idSrc.size(); ++row)
    {
        const int64_t source = idSrc[row];
        const int64_t edge = idEdge[row];
        const int64_t slot = idSlot[row];
        if (source < 0 || source >= numEdges || edge < 0 || edge >= numEdges || slot < 0 || slot >= kmax)
        {
            throw std::invalid_argument("device index is out of range");
        }
        const int64_t destination = edge * kmax + slot;
        if (seen[static_cast<size_t>(destination)])
        {
            throw std::invalid_argument("duplicate (edge, slot) is outside the uniqueness contract");
        }
        seen[static_cast<size_t>(destination)] = true;
        std::copy_n(src.begin() + source * numCols, numCols, out.begin() + destination * numCols);
    }
    return out;
}

inline bool BitEqual(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    return lhs.size() == rhs.size() &&
           (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(float)) == 0);
}

}  // namespace mattergen_grd_reference

#endif  // MATTERGEN_GATHER_RAGGED_DENSE_CPU_REFERENCE_H_
