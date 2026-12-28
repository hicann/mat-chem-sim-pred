/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EDGE_INDEX_COALESCE_TILING_H
#define EDGE_INDEX_COALESCE_TILING_H

#include <cstdint>

struct EdgeCoalesceTiling {
    int64_t numEdges;
    int64_t numUnique;
    int64_t attrDim;
    int64_t numNodes;
    int32_t hasAttr;
    int32_t routeId;
    int32_t padN;
    int32_t fixedD;
    int32_t largeNodes;
    int32_t blockDim;
};

namespace ec_plan {

constexpr int32_t kPlanFallback = 0;
constexpr int32_t kPlanTinyFixed = 1;
constexpr int32_t kPlanTinyRaw = 2;
constexpr int32_t kPlanKp1Fast = 3;
constexpr int32_t kPlanKp1Gen = 4;
constexpr int32_t kPlanUniqD8 = 5;
constexpr int32_t kPlanUniqD4 = 6;
constexpr int32_t kPlanNoAttr = 7;
constexpr int32_t kPlanLocPairs = 8;
constexpr int32_t kPlanLocGen = 9;
constexpr int32_t kPlanNomir = 10;
constexpr int32_t kPlanSpecR = 11;
constexpr int32_t kPlanMirrorZg = 12;
constexpr int32_t kPlanGen20 = 13;

inline void SetPlanRoute(
    EdgeCoalesceTiling& out, int32_t route, int32_t padN, int32_t fixedD, int32_t blocks)
{
    out.routeId = route;
    out.padN = padN;
    out.fixedD = fixedD;
    out.blockDim = blocks;
}

inline bool TryPlanSmallAndKp1(
    int64_t k, int64_t kp, int64_t d, bool hasAttr, EdgeCoalesceTiling& out)
{
    if (k <= 4 && (!hasAttr || d == 1)) {
        SetPlanRoute(out, kPlanTinyFixed, static_cast<int32_t>(k), static_cast<int32_t>(d), 1);
        return true;
    }
    if (k <= 8) {
        SetPlanRoute(out, kPlanTinyRaw, static_cast<int32_t>(k), static_cast<int32_t>(d), 1);
        return true;
    }
    if (kp == 1 && k <= 4096) {
        if (hasAttr && k <= 512 && (d == 8 || d == 4)) {
            SetPlanRoute(out, kPlanKp1Fast, 512, static_cast<int32_t>(d), 2);
            return true;
        }
        SetPlanRoute(out, kPlanKp1Gen, 0, static_cast<int32_t>(d), 2);
        return true;
    }
    return false;
}

inline bool TryPlanUniq512(int64_t k, int64_t kp, int64_t d, int64_t availCores, EdgeCoalesceTiling& out)
{
    if (kp != k || k > 512 || availCores < 6) {
        return false;
    }
    if (d == 8 || d == 4) {
        SetPlanRoute(out, (d == 8) ? kPlanUniqD8 : kPlanUniqD4, 512, static_cast<int32_t>(d), 3);
        return true;
    }
    return false;
}

inline bool TryPlanLocal512(
    int64_t k, int64_t kp, int64_t d, bool hasAttr, int64_t availCores, EdgeCoalesceTiling& out)
{
    if (hasAttr && TryPlanUniq512(k, kp, d, availCores, out)) {
        return true;
    }
    if (!hasAttr && k <= 512 && availCores >= 5) {
        SetPlanRoute(out, kPlanNoAttr, 512, 0, 5);
        return true;
    }
    bool localDim = (d == 8) || (d == 16) || (d == 32);
    if (hasAttr && k <= 512 && localDim && k * d <= 16384 && availCores >= 6) {
        int32_t rt = (k == 2 * kp) ? kPlanLocPairs : kPlanLocGen;
        SetPlanRoute(out, rt, 512, static_cast<int32_t>(d), 3);
        return true;
    }
    return false;
}

inline bool TryPlanWide512(
    int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availCores, EdgeCoalesceTiling& out)
{
    if (k > 512 || availCores < 12) {
        return false;
    }
    int32_t fd = (d == 256 && numNodes <= 4096) ? 256 : 0;
    if (k == 2 * kp) {
        SetPlanRoute(out, kPlanNomir, 512, fd, 9);
        return true;
    }
    SetPlanRoute(out, kPlanSpecR, 512, fd, 12);
    return true;
}

inline bool TryPlanWide2048(
    int64_t k, int64_t kp, int64_t d, int64_t numNodes, int64_t availCores, EdgeCoalesceTiling& out)
{
    if (k > 2048 || availCores < 16) {
        return false;
    }
    bool useMirror = (k == 2 * kp) && (k > 512) && (numNodes >= 4) && (numNodes <= 16777216);
    if (useMirror) {
        int32_t fd = (d == 32 && numNodes > 4096) ? 32 : 0;
        SetPlanRoute(out, kPlanMirrorZg, 2048, fd, 16);
        return true;
    }
    int32_t blk = (availCores >= 20) ? 20 : static_cast<int32_t>(availCores);
    int32_t pn = (k <= 512) ? 512 : ((k <= 1024) ? 1024 : 2048);
    SetPlanRoute(out, kPlanGen20, pn, 0, blk);
    return true;
}

inline bool TryPlanWideMultiCore(
    int64_t k, int64_t kp, int64_t d, int64_t numNodes, bool hasAttr, int64_t availCores, EdgeCoalesceTiling& out)
{
    bool alignD8 = hasAttr && ((d % 8) == 0) && (d <= 4096);
    if (alignD8 && TryPlanWide512(k, kp, d, numNodes, availCores, out)) {
        return true;
    }
    if (alignD8 && TryPlanWide2048(k, kp, d, numNodes, availCores, out)) {
        return true;
    }
    if (!hasAttr && k <= 2048) {
        int32_t pn = (k <= 1024) ? 1024 : 2048;
        int32_t blk = (k <= 1024) ? 8 : 16;
        SetPlanRoute(out, kPlanNoAttr, pn, 0, blk);
        return true;
    }
    return false;
}

inline bool PlanEdgeCoalesceTiling(
    int64_t k, int64_t kp, int64_t d, int64_t numNodes, bool hasAttr, int64_t availCores, EdgeCoalesceTiling& out)
{
    if (numNodes <= 0 || k < 0 || kp < 0 || (hasAttr && d <= 0)) {
        return false;
    }
    int64_t checkProd = 0;
    if (hasAttr && __builtin_mul_overflow(k, d, &checkProd)) {
        return false;
    }
    out = EdgeCoalesceTiling{k, kp, hasAttr ? d : 0, numNodes, hasAttr ? 1 : 0,
                             kPlanFallback, 0, 0, (numNodes > 4096) ? 1 : 0, 1};
    if (k == 0) {
        return true;
    }
    if (TryPlanSmallAndKp1(k, kp, d, hasAttr, out)) {
        return true;
    }
    if (TryPlanLocal512(k, kp, d, hasAttr, availCores, out)) {
        return true;
    }
    if (TryPlanWideMultiCore(k, kp, d, numNodes, hasAttr, availCores, out)) {
        return true;
    }
    SetPlanRoute(out, kPlanFallback, 0, 0, 1);
    return true;
}

}

#endif
