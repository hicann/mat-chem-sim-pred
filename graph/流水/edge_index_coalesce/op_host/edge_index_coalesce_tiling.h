/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EDGE_INDEX_COALESCE_TILING_H_
#define EDGE_INDEX_COALESCE_TILING_H_

#include <cstdint>

struct EdgeIndexCoalesceTiling
{
    uint32_t kind;
    int32_t k32;
    int64_t k;
    int64_t kp;
    int64_t d;
    uint64_t meta;
};

namespace coalesce_host_plan
{
constexpr uint32_t kTinyK3 = 1U;
constexpr uint32_t kKp1D8 = 2U;
constexpr uint32_t kKp1D4 = 3U;
constexpr uint32_t kUniqueD8 = 4U;
constexpr uint32_t kUniqueD4 = 5U;
constexpr uint32_t kLocalLowMD8 = 6U;
constexpr uint32_t kLocalPairsD16 = 7U;
constexpr uint32_t kWidePairsD256 = 8U;
constexpr uint32_t kWideGenD256 = 9U;
constexpr uint32_t kK2048PairsD32 = 10U;
constexpr uint32_t kFallback = 11U;

inline uint32_t FloatToU32Bits(float val)
{
    union FloatU32Bits
    {
        float f;
        uint32_t u;
    };
    FloatU32Bits conv{};
    conv.f = val;
    return conv.u;
}

inline float SafeNegHalfInv(int32_t n)
{
    if (n == 0 || n < 0)
    {
        return 0.0F;
    }
    return -0.5F / static_cast<float>(n);
}

inline uint64_t PackMeta(int32_t k, int32_t kp, int32_t d, int32_t nodes)
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(k) & 0xFFFU)) |
           (static_cast<uint64_t>(static_cast<uint32_t>(kp) & 0xFFFU) << 12) |
           (static_cast<uint64_t>(static_cast<uint32_t>(d) & 0x3FFU) << 24) |
           (static_cast<uint64_t>(static_cast<uint32_t>(nodes) & 0x3FFFFFFFU) << 34);
}

inline uint64_t PackU8Meta(int32_t k, int32_t nodes, float negHalfInvN)
{
    const uint32_t nc = static_cast<uint32_t>((nodes > 2097152) ? 2097153 : nodes);
    const uint32_t bits = FloatToU32Bits(negHalfInvN);
    return (static_cast<uint64_t>(static_cast<uint32_t>(k)) & 0x3FFULL) |
           ((static_cast<uint64_t>(nc) & 0x3FFFFFULL) << 10) |
           (static_cast<uint64_t>(bits) << 32);
}

inline bool ValidatePlanArgs(int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availVecCores)
{
    const bool validEdges = (k > 0) && (kp > 0) && (kp <= k);
    const bool validDims = (d > 0) && (numNodes > 0) && (availVecCores > 0);
    return validEdges && validDims;
}

inline bool TrySelectTinyOrKp1(int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availVecCores,
                               EdgeIndexCoalesceTiling& t, uint32_t& blockDim)
{
    if (availVecCores < 2)
    {
        return false;
    }
    if (k <= 4 && d == 1)
    {
        t.kind = kTinyK3;
        t.meta = PackMeta(static_cast<int32_t>(k), static_cast<int32_t>(kp), 1, 0);
        blockDim = 1U;
        return true;
    }
    if (kp <= 1 && k >= 256 && k <= 512)
    {
        if (d == 8)
        {
            t.kind = kKp1D8;
            t.meta = PackMeta(static_cast<int32_t>(k), (numNodes == 1) ? 1 : 0, 8, 0);
            blockDim = 1U;
            return true;
        }
        if (d == 4)
        {
            t.kind = kKp1D4;
            blockDim = 1U;
            return true;
        }
    }
    return false;
}

inline bool TrySelectUnique(int64_t k, int64_t kp, int64_t d, int64_t numNodes, int32_t n32,
                            bool exactF32S, bool smallNodes, EdgeIndexCoalesceTiling& t, uint32_t& blockDim)
{
    if (kp != k || !exactF32S)
    {
        return false;
    }
    if (d == 8)
    {
        t.kind = kUniqueD8;
        t.meta = PackU8Meta(static_cast<int32_t>(k), n32, SafeNegHalfInv(n32));
        blockDim = 2U;
        return true;
    }
    if (d == 4 && smallNodes && numNodes >= 2)
    {
        t.kind = kUniqueD4;
        t.meta = PackMeta(static_cast<int32_t>(k), static_cast<int32_t>(kp), 4, n32);
        blockDim = 2U;
        return true;
    }
    return false;
}

inline bool TrySelectUniqueOrLocal(int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availVecCores,
                                   EdgeIndexCoalesceTiling& t, uint32_t& blockDim)
{
    if (k > 512 || availVecCores < 4)
    {
        return false;
    }
    const bool exactF32S = (numNodes <= 16777216LL);
    const bool smallNodes = (numNodes <= 4096LL);
    const int32_t n32 = static_cast<int32_t>(exactF32S ? numNodes : 16777216LL);
    if (TrySelectUnique(k, kp, d, numNodes, n32, exactF32S, smallNodes, t, blockDim))
    {
        return true;
    }
    if (!smallNodes)
    {
        return false;
    }
    if (d == 8 && (k - kp) <= 12)
    {
        t.kind = kLocalLowMD8;
        t.meta = PackMeta(static_cast<int32_t>(k), static_cast<int32_t>(kp), 8, n32);
        blockDim = 2U;
        return true;
    }
    if (k == 2 * kp && d == 16)
    {
        t.kind = kLocalPairsD16;
        t.meta = PackMeta(static_cast<int32_t>(k), static_cast<int32_t>(kp), 16, n32);
        blockDim = 2U;
        return true;
    }
    return false;
}

inline bool TrySelectWideOrK2048(int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availVecCores,
                                 EdgeIndexCoalesceTiling& t, uint32_t& blockDim)
{
    const bool exactF32S = (numNodes <= 16777216LL);
    const bool smallNodes = (numNodes <= 4096LL);
    const int32_t n32 = static_cast<int32_t>(exactF32S ? numNodes : 16777216LL);
    const bool wideOk = (k <= 512) && (d == 256) && smallNodes && (availVecCores >= 10);
    if (wideOk)
    {
        t.meta = PackMeta(static_cast<int32_t>(k), static_cast<int32_t>(kp), 256, n32);
        t.kind = (k == 2 * kp) ? kWidePairsD256 : kWideGenD256;
        blockDim = 5U;
        return true;
    }
    const bool k2048Range = (k >= 512) && (k <= 2048) && (k == 2 * kp);
    const bool k2048Env = (d == 32) && exactF32S && (availVecCores >= 14);
    if (k2048Range && k2048Env)
    {
        t.kind = kK2048PairsD32;
        t.meta = PackMeta(static_cast<int32_t>(k), static_cast<int32_t>(kp), 32, n32);
        blockDim = 7U;
        return true;
    }
    return false;
}

inline bool BuildPlan(int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availVecCores,
                      EdgeIndexCoalesceTiling& t, uint32_t& blockDim)
{
    if (!ValidatePlanArgs(k, kp, d, numNodes, availVecCores))
    {
        return false;
    }
    t = EdgeIndexCoalesceTiling{};
    t.k = k;
    t.kp = kp;
    t.d = d;
    t.k32 = static_cast<int32_t>(k);

    if (TrySelectTinyOrKp1(k, kp, d, numNodes, availVecCores, t, blockDim))
    {
        return true;
    }
    if (TrySelectUniqueOrLocal(k, kp, d, numNodes, availVecCores, t, blockDim))
    {
        return true;
    }
    if (TrySelectWideOrK2048(k, kp, d, numNodes, availVecCores, t, blockDim))
    {
        return true;
    }
    t.kind = kFallback;
    blockDim = 1U;
    return true;
}

}  // namespace coalesce_host_plan

#endif  // EDGE_INDEX_COALESCE_TILING_H_
