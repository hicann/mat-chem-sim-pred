/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_EDGE_MESSAGE_PASSING_TILING_H
#define MESH_EDGE_MESSAGE_PASSING_TILING_H

#include <cstdint>

struct MeshEdgeMpTiling {
    int32_t numNodes;
    int32_t numEdges;
    int32_t dimN;
    int32_t dimE;
    int32_t actMode;
    int32_t useRes;
    int32_t routePath;
    int32_t subMode;
    int32_t blockDim;
    int32_t reserved0;
    int32_t reserved1;
    int32_t reserved2;
};

namespace me_mp_plan {

constexpr int32_t kRouteCubeStream = 1;
constexpr int32_t kRouteUbGraph = 2;
constexpr int32_t kRouteGeneral = 3;

constexpr int32_t kCubeCompact64 = 1;
constexpr int32_t kCubeLarge64 = 2;
constexpr int32_t kCubeLowNode32 = 3;

constexpr int32_t kUbWide64 = 1;
constexpr int32_t kUbHighEdge = 2;
constexpr int32_t kUbFastSmall = 3;
constexpr int32_t kUbGenSmall = 4;

inline int32_t SafeDivCeil(int32_t num, int32_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return (den == 0) ? 0 : ((num + den - 1) / den);
}

inline int32_t ClampBlockCount(int32_t val, int32_t hi)
{
    if (val > hi) {
        val = hi;
    }
    return (val < 1) ? 1 : val;
}

inline bool SetRoute(MeshEdgeMpTiling& out, int32_t path, int32_t sub, int32_t blk)
{
    out.routePath = path;
    out.subMode = sub;
    out.blockDim = blk;
    return true;
}

inline bool TryPlanCube64(int32_t n, int32_t e, int32_t totalAic, MeshEdgeMpTiling& out)
{
    if ((n & 15) != 0 || n < 256 || e < 2 * n || totalAic < 8) {
        return false;
    }
    if (n <= 288 && e <= 1536) {
        int32_t g = (totalAic >= 16 && (n >> 4) <= 16 && (e >> 4) <= 64) ? 16 : totalAic;
        int32_t eMax = SafeDivCeil(e >> 4, g) << 4;
        int32_t nMax = SafeDivCeil(n >> 4, g) << 4;
        if (eMax <= 128 && nMax <= 64) {
            return SetRoute(out, kRouteCubeStream, kCubeCompact64, g);
        }
    }
    int32_t g = (n < 512) ? 8 : totalAic;
    int32_t ga = g * 2;
    int32_t maxLow = SafeDivCeil((2 * n) >> 4, ga) << 4;
    int32_t maxUpp = SafeDivCeil((e - 2 * n) >> 4, ga) << 4;
    int32_t maxNod = SafeDivCeil(n >> 4, g) << 4;
    if (maxLow <= 448 && maxUpp <= 1024 && maxNod <= 448) {
        return SetRoute(out, kRouteCubeStream, kCubeLarge64, g);
    }
    return false;
}

inline bool TryPlanCubeStream(
    int32_t n, int32_t e, int32_t dn, int32_t de, int32_t totalAic, int32_t halfAic, MeshEdgeMpTiling& out)
{
    if (dn != de || (e & 15) != 0) {
        return false;
    }
    if (dn == 64 && TryPlanCube64(n, e, totalAic, out)) {
        return true;
    }
    if (dn == 32 && n <= 16 && e >= 2048 && halfAic >= 8) {
        int32_t maxE = SafeDivCeil(e >> 3, halfAic * 2) << 3;
        if (maxE <= 640) {
            return SetRoute(out, kRouteCubeStream, kCubeLowNode32, halfAic);
        }
    }
    return false;
}

inline bool TryPlanFastSmall(int32_t n, int32_t e, int32_t dn, int32_t halfAic, MeshEdgeMpTiling& out)
{
    if (n > 64 || e > 512) {
        return false;
    }
    int32_t fb = 8;
    if (n <= 8 && e <= 16) {
        fb = 1;
    } else if (n <= 16) {
        fb = 2;
    } else if (dn == 32 && n >= 32) {
        fb = halfAic;
    }
    fb = ClampBlockCount(fb, halfAic);
    int32_t fga = (fb == 1) ? 1 : (fb * 2);
    if (SafeDivCeil(n, fga) <= 16) {
        return SetRoute(out, kRouteUbGraph, kUbFastSmall, fb);
    }
    return false;
}

inline bool TryPlanUbEqDim(
    int32_t n, int32_t e, int32_t dn, int32_t totalAic, int32_t halfAic, MeshEdgeMpTiling& out)
{
    if ((e & 7) != 0) {
        return false;
    }
    if (dn == 64 && n <= 128 && e <= 512 && halfAic >= 8) {
        if (SafeDivCeil(n, totalAic * 2) <= 16) {
            return SetRoute(out, kRouteUbGraph, kUbWide64, totalAic);
        }
    }
    bool isPow2Small = (dn == 32) || (dn == 16) || (dn == 8);
    if (!isPow2Small) {
        return false;
    }
    if (n <= 64 && e > 8 * n && halfAic >= 8) {
        int32_t maxE = SafeDivCeil(e >> 3, halfAic * 2) << 3;
        if (maxE <= 128) {
            return SetRoute(out, kRouteUbGraph, kUbHighEdge, halfAic);
        }
    }
    return TryPlanFastSmall(n, e, dn, halfAic, out);
}

inline bool TryPlanGenSmall(int32_t n, int32_t e, int32_t dn, int32_t de, int32_t halfAic, MeshEdgeMpTiling& out)
{
    int32_t smBlocks = halfAic;
    if (n <= 8 && e <= 16) {
        smBlocks = 1;
    } else if (n <= 16) {
        smBlocks = 2;
    }
    smBlocks = ClampBlockCount(smBlocks, halfAic);
    int32_t smGa = (smBlocks == 1) ? 1 : (smBlocks * 2);
    int32_t smMn = SafeDivCeil(n, smGa);
    bool fitDim = (n <= 64) && (e <= 512) && (dn <= 40) && (de <= 32);
    bool fitAttr = ((de & 7) == 0) || (static_cast<int64_t>(e) * de <= 6144);
    if (fitDim && smMn <= 16 && fitAttr) {
        return SetRoute(out, kRouteUbGraph, kUbGenSmall, smBlocks);
    }
    return false;
}

inline bool PlanMeshEdgeMpTiling(
    int32_t n, int32_t e, int32_t dn, int32_t de, int32_t act, bool residual, int32_t availAic, MeshEdgeMpTiling& out)
{
    if (n <= 0 || e <= 0 || dn <= 0 || de <= 0) {
        return false;
    }
    int64_t checkProd = 0;
    if (__builtin_mul_overflow(static_cast<int64_t>(n), static_cast<int64_t>(dn), &checkProd) ||
        __builtin_mul_overflow(static_cast<int64_t>(e), static_cast<int64_t>(de), &checkProd)) {
        return false;
    }
    out = MeshEdgeMpTiling{n, e, dn, de, act, residual ? 1 : 0, kRouteGeneral, 0, 1, 0, 0, 0};
    int32_t totalAic = (availAic > 0) ? availAic : 20;
    if (totalAic > 24) {
        totalAic = 24;
    }
    int32_t halfAic = (totalAic >= 2) ? (totalAic >> 1) : totalAic;
    if (TryPlanCubeStream(n, e, dn, de, totalAic, halfAic, out)) {
        return true;
    }
    if (dn == de && TryPlanUbEqDim(n, e, dn, totalAic, halfAic, out)) {
        return true;
    }
    if (TryPlanGenSmall(n, e, dn, de, halfAic, out)) {
        return true;
    }
    return SetRoute(out, kRouteGeneral, 0, (n <= 8) ? 1 : ClampBlockCount(halfAic, halfAic));
}

}

#endif
