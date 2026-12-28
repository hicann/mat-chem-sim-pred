/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_FALLBACK_H
#define KUNIT_EC_FALLBACK_H

#include "kunit_ec_common.h"

namespace ec_coal_dev {

__aicore__ inline bool EcPermLess(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, int32_t a, int32_t b)
{
    int32_t sa = src[a];
    int32_t sb = src[b];
    if (sa != sb) {
        return sa < sb;
    }
    int32_t da = dst[a];
    int32_t db = dst[b];
    if (da != db) {
        return da < db;
    }
    return a < b;
}

__aicore__ inline void EcHeapSiftDown(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* perm,
    int64_t startPos, int64_t limit, int32_t value)
{
    int64_t pos = startPos;
    while (true) {
        int64_t child = pos * 2 + 1;
        if (child >= limit) {
            break;
        }
        int64_t best = child;
        if (child + 1 < limit && EcPermLess(src, dst, perm[child], perm[child + 1])) {
            best = child + 1;
        }
        if (!EcPermLess(src, dst, value, perm[best])) {
            break;
        }
        perm[pos] = perm[best];
        pos = best;
    }
    perm[pos] = value;
}

__aicore__ inline void EcHeapSortPerm(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* perm, int64_t k)
{
    for (int64_t i = 0; i < k; ++i) {
        perm[i] = static_cast<int32_t>(i);
    }
    for (int64_t root = k / 2; root > 0; --root) {
        int64_t pos = root - 1;
        EcHeapSiftDown(src, dst, perm, pos, k, perm[pos]);
    }
    for (int64_t end = k - 1; end > 0; --end) {
        int32_t val = perm[end];
        perm[end] = perm[0];
        EcHeapSiftDown(src, dst, perm, 0, end, val);
    }
}

__aicore__ inline void EcZeroAttrRow(const EcKernelArgs& args, int64_t row)
{
    if (args.hasAttr == 0) {
        return;
    }
    for (int64_t j = 0; j < args.attrDim; ++j) {
        args.outAttr[row * args.attrDim + j] = 0.0f;
    }
}

__aicore__ inline void EcPackGroupsAndInvert(const EcKernelArgs& args)
{
    int64_t groups = 0;
    int32_t prev = -1;
    for (int64_t q = 0; q < args.numEdges; ++q) {
        int32_t p = args.inverse[q];
        bool first = (q == 0) || (args.src[p] != args.src[prev]) || (args.dst[p] != args.dst[prev]);
        if (first) {
            if (groups < args.numUnique) {
                args.outSrc[groups] = args.src[p];
                args.outDst[groups] = args.dst[p];
                EcZeroAttrRow(args, groups);
            }
            ++groups;
        }
        uint32_t packed = (static_cast<uint32_t>(p) << 12) |
                          (static_cast<uint32_t>(groups - 1) & kEcGroupMask);
        args.inverse[q] = static_cast<int32_t>(packed);
        prev = p;
    }
    for (int64_t start = 0; start < args.numEdges; ++start) {
        uint32_t cur = static_cast<uint32_t>(args.inverse[start]);
        if ((cur & kEcCycleMark) != 0u) {
            continue;
        }
        int64_t dest = static_cast<int64_t>(cur >> 12);
        uint32_t grp = cur & kEcGroupMask;
        while (dest != start) {
            uint32_t nxt = static_cast<uint32_t>(args.inverse[dest]);
            args.inverse[dest] = static_cast<int32_t>(kEcCycleMark | grp);
            grp = nxt & kEcGroupMask;
            dest = static_cast<int64_t>(nxt >> 12);
        }
        args.inverse[start] = static_cast<int32_t>(kEcCycleMark | grp);
    }
    for (int64_t k = 0; k < args.numEdges; ++k) {
        args.inverse[k] = static_cast<int32_t>(static_cast<uint32_t>(args.inverse[k]) & kEcGroupMask);
    }
}

__aicore__ inline void EcFallbackExec(const EcKernelArgs& args)
{
    if (get_block_idx() != 0 || args.numEdges <= 0) {
        return;
    }
    EcHeapSortPerm(args.src, args.dst, args.inverse, args.numEdges);
    EcPackGroupsAndInvert(args);
    if (args.hasAttr == 0) {
        return;
    }
    for (int64_t k = 0; k < args.numEdges; ++k) {
        int64_t m = static_cast<int64_t>(args.inverse[k]);
        if (m < 0 || m >= args.numUnique) {
            continue;
        }
        for (int64_t j = 0; j < args.attrDim; ++j) {
            args.outAttr[m * args.attrDim + j] += args.attr[k * args.attrDim + j];
        }
    }
}

}

#endif
