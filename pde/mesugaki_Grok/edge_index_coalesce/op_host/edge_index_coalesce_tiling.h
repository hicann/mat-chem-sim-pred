/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

struct SmallPlan {
    uint32_t k;
    uint32_t d;
    uint32_t nodes;
    uint32_t mode;
    uint32_t outU;
    uint32_t uSplit;
};

struct LargePlan {
    uint32_t k;
    uint32_t d;
    uint32_t nodes;
    uint32_t shift;
    uint32_t subCap;
    uint32_t metaPacked;
    uint64_t offDst;
    uint64_t offIdx;
    uint64_t offGrp;
    uint64_t offSub;
    uint64_t offMeta;
    uint64_t offRank;
};

namespace edge_tiling {

constexpr uint32_t TINY_LIMIT = 8u;
constexpr uint32_t SMALL512_LIMIT = 512u;
constexpr uint32_t SMALL2K_LIMIT = 2048u;
constexpr uint32_t SMALL4K_LIMIT = 4096u;
constexpr uint32_t SUB_BUCKET_CAP = 32768u;
constexpr uint32_t KEY30_MAX_NODES = 1048576u;

inline uint64_t PackKD(uint32_t k, uint32_t d)
{
    return (static_cast<uint64_t>(d) << 32) | static_cast<uint64_t>(k);
}

inline uint64_t PackSmallMeta(
    uint32_t k, uint32_t d, uint32_t outU,
    uint32_t nodeShift, uint32_t per, uint32_t rem)
{
    return (static_cast<uint64_t>(k) & 0x1FFFULL)
        | ((static_cast<uint64_t>(d) & 0x3FFULL) << 13)
        | ((static_cast<uint64_t>(outU) & 0x1FFFULL) << 23)
        | ((static_cast<uint64_t>(nodeShift) & 0x1FULL) << 36)
        | ((static_cast<uint64_t>(per) & 0x7FFULL) << 41)
        | ((static_cast<uint64_t>(rem) & 0x3FULL) << 52);
}

inline uint64_t PackSmallMetaNodes(
    uint32_t k, uint32_t d, uint32_t outU,
    uint32_t nodeShift, uint32_t nodes)
{
    return (static_cast<uint64_t>(k) & 0x1FFFULL)
        | ((static_cast<uint64_t>(d) & 0x3FFULL) << 13)
        | ((static_cast<uint64_t>(outU) & 0x1FFFULL) << 23)
        | ((static_cast<uint64_t>(nodeShift) & 0x1FULL) << 36)
        | ((static_cast<uint64_t>(nodes) & 0x7FFFFFULL) << 41);
}

}  // namespace edge_tiling
