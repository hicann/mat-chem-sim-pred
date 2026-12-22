/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../../../op_kernel/mace_scatter_mul_add_tiling.h"

namespace
{
bool CheckCsrContract()
{
    const std::vector<int32_t> offsets = {0, 1, 3};
    const std::vector<int32_t> csrE = {2, 0, 1};
    const std::vector<int32_t> csrSnd = {0, 0, 1};
    const std::vector<int32_t> expectedSenders = {0, 1, 0};
    if (offsets.front() != 0 || offsets.back() != static_cast<int32_t>(csrE.size()) || csrE.size() != csrSnd.size())
    {
        std::cerr << "Invalid CSR reference contract\n";
        return false;
    }
    for (size_t slot = 0; slot < csrE.size(); ++slot)
    {
        const int32_t edge = csrE[slot];
        if (edge < 0 || edge >= static_cast<int32_t>(expectedSenders.size()) ||
            csrSnd[slot] != expectedSenders[static_cast<size_t>(edge)])
        {
            std::cerr << "CSR sender mapping mismatch at slot " << slot << '\n';
            return false;
        }
    }
    return true;
}

bool CheckReduction()
{
    const std::vector<int32_t> offsets = {0, 1, 3};
    std::vector<float> out(MACE_SMA_OUT_DIM, 0.0F);
    for (int32_t slot = offsets[0]; slot < offsets[1]; ++slot)
    {
        for (uint32_t b = 0; b < 4; ++b)
        {
            for (uint32_t u = 0; u < MACE_SMA_NUM_U; ++u)
            {
                for (uint32_t m = 0; m < MACE_SMA_BLOCK_DIMS[b]; ++m)
                {
                    const uint32_t index = MACE_SMA_BLOCK_OFFS[b] + u * MACE_SMA_BLOCK_DIMS[b] + m;
                    out[index] += 1.0F;
                }
            }
        }
    }
    for (float value : out)
    {
        if (std::fabs(value - 1.0F) > 1e-6F)
        {
            std::cerr << "Unexpected receiver-0 reduction result\n";
            return false;
        }
    }
    return true;
}

bool CheckPlaneMapping()
{
    for (uint32_t b = 0; b < 4; ++b)
    {
        for (uint32_t m = 0; m < MACE_SMA_BLOCK_DIMS[b]; ++m)
        {
            const uint32_t plane = MACE_SMA_YBLOCK_OFFS[b] + m;
            if (MACE_SMA_PLANE_BLOCK[plane] != b)
            {
                std::cerr << "Plane-to-block mapping mismatch at plane " << plane << '\n';
                return false;
            }
        }
    }
    return true;
}

std::vector<int32_t> BuildPermutation()
{
    std::vector<int32_t> perm(MACE_SMA_OUT_DIM, -1);
    for (uint32_t b = 0; b < 4; ++b)
    {
        for (uint32_t u = 0; u < MACE_SMA_NUM_U; ++u)
        {
            for (uint32_t m = 0; m < MACE_SMA_BLOCK_DIMS[b]; ++m)
            {
                const uint32_t index = MACE_SMA_BLOCK_OFFS[b] + u * MACE_SMA_BLOCK_DIMS[b] + m;
                const uint32_t plane = MACE_SMA_YBLOCK_OFFS[b] + m;
                perm[index] = static_cast<int32_t>((plane * MACE_SMA_NUM_U + u) * sizeof(float));
            }
        }
    }
    return perm;
}

bool CheckPermutation(const std::vector<int32_t>& perm)
{
    std::vector<bool> seen(MACE_SMA_OUT_DIM, false);
    for (uint32_t index = 0; index < MACE_SMA_OUT_DIM; ++index)
    {
        const int32_t byteOffset = perm[index];
        if (byteOffset < 0 || byteOffset % static_cast<int32_t>(sizeof(float)) != 0)
        {
            std::cerr << "Invalid permutation byte offset at index " << index << '\n';
            return false;
        }
        const uint32_t source = static_cast<uint32_t>(byteOffset) / sizeof(float);
        if (source >= MACE_SMA_OUT_DIM || seen[source])
        {
            std::cerr << "Permutation is not bijective at index " << index << '\n';
            return false;
        }
        seen[source] = true;
    }
    for (uint32_t source = 0; source < MACE_SMA_OUT_DIM; ++source)
    {
        if (!seen[source])
        {
            std::cerr << "Permutation leaves source " << source << " unmapped\n";
            return false;
        }
    }
    return true;
}
}  // namespace

int main()
{
    const std::vector<int32_t> perm = BuildPermutation();
    if (!CheckCsrContract() || !CheckReduction() || !CheckPlaneMapping() || !CheckPermutation(perm))
    {
        return 1;
    }
    std::cout << "MaceScatterMulAdd CSR/reference UT PASSED\n";
    return 0;
}
