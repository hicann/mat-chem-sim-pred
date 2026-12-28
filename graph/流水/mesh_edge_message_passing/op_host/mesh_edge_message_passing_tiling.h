/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_EDGE_MESSAGE_PASSING_TILING_H_
#define MESH_EDGE_MESSAGE_PASSING_TILING_H_

#include <cstddef>
#include <cstdint>
#include <limits>

struct MeshEdgeMessagePassingTiling
{
    uint32_t kind;
    int32_t n;
    int32_t e;
    int32_t dn;
    int32_t de;
    int32_t act;
    int32_t residual;
    int32_t workers;
};

namespace mesh_mp_host_plan
{
constexpr uint32_t kMicroE1Leaf = 1U;
constexpr uint32_t kMicroAiv = 2U;
constexpr uint32_t kD16Micro = 3U;
constexpr uint32_t kD16Vcg0Bar = 4U;
constexpr uint32_t kD16Vnchw = 5U;
constexpr uint32_t kD16Brcb = 6U;
constexpr uint32_t kD16Cube = 7U;
constexpr uint32_t kLowNodeD32Cube = 8U;
constexpr uint32_t kD32Local = 9U;
constexpr uint32_t kD32Brcb = 10U;
constexpr uint32_t kD64Direct = 11U;
constexpr uint32_t kD64DstLocal = 12U;
constexpr uint32_t kD64Stream = 13U;
constexpr uint32_t kGen64Aiv1Bar = 14U;
constexpr uint32_t kGeneralAiv = 15U;

inline int64_t Up64(int64_t x) { return (x + 63LL) & ~63LL; }
inline size_t MinWs(size_t needBytes) { return (needBytes < 2097152ULL) ? 2097152ULL : needBytes; }

inline int32_t SafeDivI32(int32_t a, int32_t b)
{
    if (b == 0 || b < 0)
    {
        return 0;
    }
    return a / b;
}

inline int32_t SafeCeilDivI32(int32_t a, int32_t b)
{
    if (b == 0 || b < 0)
    {
        return 0;
    }
    return (a + b - 1) / b;
}

inline size_t PlanLocalBytes(int64_t n, int32_t nCube)
{
    int64_t pos = 0;
    pos = Up64(pos + static_cast<int64_t>(nCube) * 12800LL) + 256LL;
    pos = Up64(pos + static_cast<int64_t>(nCube) * 1024LL) + 256LL;
    pos = Up64(pos + static_cast<int64_t>(nCube) * 24576LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    return MinWs(static_cast<size_t>(pos) * sizeof(float) + 512ULL);
}

inline size_t PlanStreamBytes(int64_t n)
{
    int64_t pos = 0;
    pos = Up64(pos + n * 64LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    pos = Up64(pos + n * 64LL) + 4096LL;
    return MinWs(static_cast<size_t>(pos) * sizeof(float) + 256ULL);
}

inline bool ValidatePlanArgs(int64_t n64, int64_t e64, int64_t dn64, int64_t de64, int64_t act64, int64_t availAic)
{
    const bool dimsPos = (n64 > 0) && (e64 >= 0) && (dn64 > 0) && (de64 > 0);
    const bool actCoreOk = ((act64 == 0) || (act64 == 1)) && (availAic > 0);
    const int64_t i32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const bool inRange = (n64 <= i32Max) && (e64 <= i32Max) && (dn64 <= 4096) && (de64 <= 4096);
    return dimsPos && actCoreOk && inRange;
}

inline bool TrySelectD16Small(int32_t dieG, MeshEdgeMessagePassingTiling& t, uint32_t& blockDim)
{
    if (t.e >= 1 && t.e <= 16 && t.n <= 16 && t.act == 0)
    {
        t.kind = kD16Micro;
        blockDim = 1U;
        return true;
    }
    const bool vcgRange = (t.n > 16) && (t.n <= 32) && (t.e > 32) && (t.e <= 64);
    const bool vcgProps = (t.act == 0) && ((t.e & 7) == 0) && (dieG >= 4);
    if (vcgRange && vcgProps)
    {
        t.kind = kD16Vcg0Bar;
        blockDim = 4U;
        return true;
    }
    return false;
}

inline bool TrySelectD16(int64_t n64, int32_t dieG, int32_t dieV,
                         MeshEdgeMessagePassingTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    if (TrySelectD16Small(dieG, t, blockDim))
    {
        return true;
    }
    if (t.e >= 1 && t.e <= 256 && t.n <= 64 && dieV >= 2)
    {
        const int32_t reqAic = (t.n + 7) >> 3;
        const int32_t blk = (reqAic < dieG) ? ((reqAic > 0) ? reqAic : 1) : dieG;
        const int32_t workers = blk * 2;
        t.workers = workers;
        t.kind = (t.n <= 16 && workers <= 4) ? kD16Vnchw : kD16Brcb;
        blockDim = static_cast<uint32_t>(blk);
        return true;
    }
    if (t.e > 256 && t.e <= 4096 && t.n <= 32 && dieG >= 2)
    {
        const size_t projElems = static_cast<size_t>(dieG) * 2048ULL;
        const size_t partElems = static_cast<size_t>(Up64(static_cast<int64_t>(dieV) * n64 * 16LL));
        t.kind = kD16Cube;
        blockDim = static_cast<uint32_t>(dieG);
        wsBytes = MinWs((projElems + partElems) * sizeof(float) + 256ULL);
        return true;
    }
    return false;
}

inline bool TrySelectD32(int32_t dieG, int32_t dieV, int32_t actN,
                         MeshEdgeMessagePassingTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    if (t.n <= 8 && t.e > 256 && ((t.e & 15) == 0) && dieG >= 8)
    {
        const int32_t g8 = t.e >> 3;
        const int32_t maxEAiv = SafeCeilDivI32(g8, dieV) << 3;
        const int32_t minEAiv = SafeDivI32(g8, dieV) << 3;
        if (maxEAiv <= 512 && minEAiv >= 4 * dieV)
        {
            t.kind = kLowNodeD32Cube;
            blockDim = static_cast<uint32_t>(dieG);
            return true;
        }
    }
    const bool localRange = (t.e > 128) && (t.e <= 256) && (t.n <= 64);
    const bool localCore = (SafeCeilDivI32(t.n, dieV) <= 8) && (dieG >= 2);
    if (localRange && localCore)
    {
        t.kind = kD32Local;
        blockDim = static_cast<uint32_t>(dieG);
        wsBytes = MinWs(static_cast<size_t>(dieG) * 4096ULL * sizeof(float) + 256ULL);
        return true;
    }
    if (t.e >= 1 && t.e <= 256 && t.n <= 64 && dieV >= 2)
    {
        t.kind = kD32Brcb;
        t.workers = actN;
        blockDim = static_cast<uint32_t>(dieG);
        return true;
    }
    return false;
}

inline bool TrySelectD64(int64_t n64, int64_t e64, int32_t chipG, int32_t dieG, int32_t dieV,
                         MeshEdgeMessagePassingTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    if (t.n < 128 || t.e < 512 || dieG < 2)
    {
        return false;
    }
    if (t.n <= 512 && t.e <= 2048 && SafeCeilDivI32(t.n, dieV) <= 32)
    {
        t.kind = kD64DstLocal;
        blockDim = static_cast<uint32_t>(dieG);
        wsBytes = PlanLocalBytes(n64, dieG);
        return true;
    }
    const int32_t useAic = (e64 > 8192) ? chipG : dieG;
    t.kind = kD64Stream;
    blockDim = static_cast<uint32_t>(useAic);
    wsBytes = PlanStreamBytes(n64);
    return true;
}

inline bool CheckGen64Align(const MeshEdgeMessagePassingTiling& t, int32_t dieV)
{
    const int32_t mn = SafeCeilDivI32(t.n, dieV);
    const bool dAlign = ((t.de & 3) == 0) && ((t.dn & 3) == 0);
    const bool wAlign = ((((2 * t.dn + t.de) * t.de) & 7) == 0) && ((((t.dn + t.de) * t.dn) & 7) == 0);
    const bool ioAlign = (((t.n * t.dn) & 7) == 0) && (((t.e * t.de) & 7) == 0);
    const bool ubOk = (mn <= 4) && (mn * t.dn <= 255);
    return dAlign && wAlign && ioAlign && ubOk;
}

inline bool TrySelectGen64(int32_t dieG, int32_t dieV, MeshEdgeMessagePassingTiling& t, uint32_t& blockDim)
{
    const int32_t dnAl8 = (t.dn + 7) & ~7;
    const bool dimBounds = (t.dn <= 40) && (t.de <= 22) && (dnAl8 + t.de <= 64);
    const bool graphBounds = (t.n <= 64) && (t.e >= 1) && (t.e <= 256);
    const bool alignEnv = ((t.e & 7) == 0) && (dieG >= 8);
    if (!dimBounds || !graphBounds || !alignEnv)
    {
        return false;
    }
    if (CheckGen64Align(t, dieV))
    {
        t.kind = kGen64Aiv1Bar;
        blockDim = static_cast<uint32_t>(dieG);
        return true;
    }
    return false;
}

inline bool TrySelectMicro(MeshEdgeMessagePassingTiling& t, uint32_t& blockDim)
{
    if (t.act != 0)
    {
        return false;
    }
    if (t.e <= 1 && t.de <= 1 && t.n <= 4 && t.dn <= 4)
    {
        t.kind = kMicroE1Leaf;
        blockDim = 1U;
        return true;
    }
    if (t.n <= 8 && t.e <= 8 && t.dn <= 8 && t.de <= 8)
    {
        t.kind = kMicroAiv;
        blockDim = 1U;
        return true;
    }
    return false;
}

inline bool BuildPlan(int64_t n64, int64_t e64, int64_t dn64, int64_t de64, int64_t act64, bool residual,
                      int64_t availAic, MeshEdgeMessagePassingTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    if (!ValidatePlanArgs(n64, e64, dn64, de64, act64, availAic))
    {
        return false;
    }
    const int32_t chipG = (availAic > 20) ? 20 : static_cast<int32_t>(availAic);
    const int32_t dieG = (chipG > 10) ? 10 : chipG;
    const int32_t dieV = dieG * 2;
    const int32_t actN = (static_cast<int32_t>(n64) < dieV) ? static_cast<int32_t>(n64) : dieV;

    t = MeshEdgeMessagePassingTiling{};
    t.n = static_cast<int32_t>(n64);
    t.e = static_cast<int32_t>(e64);
    t.dn = static_cast<int32_t>(dn64);
    t.de = static_cast<int32_t>(de64);
    t.act = static_cast<int32_t>(act64);
    t.residual = residual ? 1 : 0;
    t.workers = actN;
    wsBytes = 0U;

    if (TrySelectMicro(t, blockDim)) { return true; }
    if (t.dn == t.de)
    {
        if (t.dn == 16 && TrySelectD16(n64, dieG, dieV, t, blockDim, wsBytes)) { return true; }
        if (t.dn == 32 && TrySelectD32(dieG, dieV, actN, t, blockDim, wsBytes)) { return true; }
        if (t.dn == 64 && TrySelectD64(n64, e64, chipG, dieG, dieV, t, blockDim, wsBytes)) { return true; }
    }
    if (TrySelectGen64(dieG, dieV, t, blockDim)) { return true; }
    t.kind = kGeneralAiv;
    blockDim = static_cast<uint32_t>(dieG);
    return true;
}

}  // namespace mesh_mp_host_plan

#endif  // MESH_EDGE_MESSAGE_PASSING_TILING_H_
