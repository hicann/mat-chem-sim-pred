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

#include "kernel_operator.h"

namespace nl_impl
{

using namespace AscendC;

constexpr uint32_t kMaxK = 128U;
constexpr uint32_t kMaxCells = 32768U;
constexpr uint32_t kMaxGridDim = 32U;
constexpr uint32_t kInfBits = 0x7F800000U;

enum PathId : uint32_t
{
    kSmallResident = 0U,
    kCellList = 1U,
};

struct KernelTiling
{
    uint32_t batch, atoms, kCap, rcutBits;
    uint32_t pathKey, blockDim, wsPerCoreBytes;
};

union F32Bits
{
    float f;
    uint32_t u;
};

__aicore__ inline float BitsToFloat(uint32_t u)
{
    F32Bits b{};
    b.u = u;
    return b.f;
}

__aicore__ inline uint32_t Align64(uint32_t n) { return (n + 63U) & ~63U; }

__aicore__ inline float RoundHalfToEvenF32(float v)
{
    if (v >= 8388608.0F || v <= -8388608.0F)
    {
        return v;
    }
    int32_t tr = static_cast<int32_t>(v);
    float ft = static_cast<float>(tr);
    if (v < ft)
    {
        tr -= 1;
        ft = static_cast<float>(tr);
    }
    const float diff = v - ft;
    if (diff > 0.5F || (diff == 0.5F && (tr & 1) != 0))
    {
        tr += 1;
    }
    return static_cast<float>(tr);
}

__aicore__ inline int32_t FloorF32(float v)
{
    int32_t tr = static_cast<int32_t>(v);
    if (v < static_cast<float>(tr))
    {
        tr -= 1;
    }
    return tr;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.batch = raw->batch;
    plan.atoms = raw->atoms;
    plan.kCap = raw->kCap;
    plan.rcutBits = raw->rcutBits;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    plan.wsPerCoreBytes = raw->wsPerCoreBytes;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreF32(__gm__ float* dst, __ubuf__ float* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreI32(__gm__ int32_t* dst, __ubuf__ int32_t* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline float HardwareSqrt(float val, __ubuf__ float* sqUb)
{
    if (val <= 0.0F)
    {
        return 0.0F;
    }
    sqUb[0] = val;
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    set_mask_norm();
    set_vector_mask(0ULL, 1ULL);
    vsqrt(sqUb, sqUb, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    float r = sqUb[0];
    if (r > 0.0F)
    {
        r = 0.5F * (r + val / r);
    }
    return r;
}

__aicore__ inline void InvertBox3x3(const float box[9], float inv[9])
{
    const float c00 = box[4] * box[8] - box[5] * box[7];
    const float c01 = box[5] * box[6] - box[3] * box[8];
    const float c02 = box[3] * box[7] - box[4] * box[6];
    const float c10 = box[7] * box[2] - box[8] * box[1];
    const float c11 = box[8] * box[0] - box[6] * box[2];
    const float c12 = box[6] * box[1] - box[7] * box[0];
    const float c20 = box[1] * box[5] - box[2] * box[4];
    const float c21 = box[2] * box[3] - box[0] * box[5];
    const float c22 = box[0] * box[4] - box[1] * box[3];
    const float det = box[0] * c00 + box[1] * c01 + box[2] * c02;
    const float invDet = (det != 0.0F) ? (1.0F / det) : 0.0F;
    inv[0] = c00 * invDet;
    inv[1] = c10 * invDet;
    inv[2] = c20 * invDet;
    inv[3] = c01 * invDet;
    inv[4] = c11 * invDet;
    inv[5] = c21 * invDet;
    inv[6] = c02 * invDet;
    inv[7] = c12 * invDet;
    inv[8] = c22 * invDet;
}

__aicore__ inline float MinImageDistSq(float fx, float fy, float fz, float gx, float gy, float gz, const float box[9])
{
    float dfx = fx - gx;
    float dfy = fy - gy;
    float dfz = fz - gz;
    dfx -= RoundHalfToEvenF32(dfx);
    dfy -= RoundHalfToEvenF32(dfy);
    dfz -= RoundHalfToEvenF32(dfz);
    const float dx = dfx * box[0] + dfy * box[3] + dfz * box[6];
    const float dy = dfx * box[1] + dfy * box[4] + dfz * box[7];
    const float dz = dfx * box[2] + dfy * box[5] + dfz * box[8];
    return dx * dx + dy * dy + dz * dz;
}

__aicore__ inline void InsertTopK(float distVal, int32_t jIdx, uint32_t kCap, uint32_t* count, __ubuf__ float* dUb,
                                  __ubuf__ int32_t* iUb)
{
    uint32_t cnt = *count;
    if (cnt == kCap)
    {
        const float lastD = dUb[kCap - 1U];
        const int32_t lastI = iUb[kCap - 1U];
        if (distVal > lastD || (distVal == lastD && jIdx >= lastI))
        {
            return;
        }
    }
    else
    {
        cnt += 1U;
        *count = cnt;
    }
    uint32_t pos = cnt - 1U;
    while (pos > 0U)
    {
        const float prevD = dUb[pos - 1U];
        const int32_t prevI = iUb[pos - 1U];
        if (distVal < prevD || (distVal == prevD && jIdx < prevI))
        {
            dUb[pos] = prevD;
            iUb[pos] = prevI;
            --pos;
        }
        else
        {
            break;
        }
    }
    dUb[pos] = distVal;
    iUb[pos] = jIdx;
}

__aicore__ inline void EmitAtomSlots(GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm, uint64_t atomSlotBase,
                                     uint64_t atomNumOff, uint32_t cnt, uint32_t kCap, __ubuf__ int32_t* iUb,
                                     __ubuf__ float* dUb, __ubuf__ int32_t* nUb)
{
    const float infF = BitsToFloat(kInfBits);
    for (uint32_t s = cnt; s < kCap; ++s)
    {
        iUb[s] = -1;
        dUb[s] = infF;
    }
    nUb[0] = static_cast<int32_t>(cnt);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    StoreI32(reinterpret_cast<__gm__ int32_t*>(idxGm) + atomSlotBase, iUb, kCap);
    StoreF32(reinterpret_cast<__gm__ float*>(distGm) + atomSlotBase, dUb, kCap);
    StoreI32(reinterpret_cast<__gm__ int32_t*>(numGm) + atomNumOff, nUb, 1U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
}

__aicore__ inline void ConvertPosToFracUb(__ubuf__ float* fracUb, uint32_t atoms, const float invL[9])
{
    for (uint32_t i = 0U; i < atoms; ++i)
    {
        const float px = fracUb[i * 3U + 0U];
        const float py = fracUb[i * 3U + 1U];
        const float pz = fracUb[i * 3U + 2U];
        fracUb[i * 3U + 0U] = px * invL[0] + py * invL[3] + pz * invL[6];
        fracUb[i * 3U + 1U] = px * invL[1] + py * invL[4] + pz * invL[7];
        fracUb[i * 3U + 2U] = px * invL[2] + py * invL[5] + pz * invL[8];
    }
}

__aicore__ inline uint32_t ScanSmallAtomNeighbors(__ubuf__ const float* fracUb, uint32_t i, const float boxL[9],
                                                  float rCut, const KernelTiling& plan, __ubuf__ float* dUb,
                                                  __ubuf__ int32_t* iUb, __ubuf__ float* sqUb)
{
    uint32_t cnt = 0U;
    const float rCut2 = rCut * rCut;
    const float fx = fracUb[i * 3U + 0U];
    const float fy = fracUb[i * 3U + 1U];
    const float fz = fracUb[i * 3U + 2U];
    for (uint32_t j = 0U; j < plan.atoms; ++j)
    {
        if (j == i)
        {
            continue;
        }
        const float d2 = MinImageDistSq(fx, fy, fz, fracUb[j * 3U], fracUb[j * 3U + 1U], fracUb[j * 3U + 2U], boxL);
        if (d2 < rCut2)
        {
            const float d = HardwareSqrt(d2, sqUb);
            if (d < rCut)
            {
                InsertTopK(d, static_cast<int32_t>(j), plan.kCap, &cnt, dUb, iUb);
            }
        }
    }
    return cnt;
}

__aicore__ inline void RunSmallBatch(GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, uint32_t b,
                                     const KernelTiling& plan)
{
    __ubuf__ float* fracUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* boxUb = reinterpret_cast<__ubuf__ float*>(8192U);
    __ubuf__ float* dUb = reinterpret_cast<__ubuf__ float*>(8448U);
    __ubuf__ int32_t* iUb = reinterpret_cast<__ubuf__ int32_t*>(9216U);
    __ubuf__ int32_t* nUb = reinterpret_cast<__ubuf__ int32_t*>(9984U);
    __ubuf__ float* sqUb = reinterpret_cast<__ubuf__ float*>(10240U);

    LoadF32(boxUb, reinterpret_cast<__gm__ float*>(box) + static_cast<uint64_t>(b) * 9U, 9U);
    LoadF32(fracUb, reinterpret_cast<__gm__ float*>(pos) + static_cast<uint64_t>(b) * plan.atoms * 3U, plan.atoms * 3U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    float boxL[9];
    float invL[9];
    for (uint32_t k = 0U; k < 9U; ++k)
    {
        boxL[k] = boxUb[k];
    }
    InvertBox3x3(boxL, invL);
    ConvertPosToFracUb(fracUb, plan.atoms, invL);

    const float rCut = BitsToFloat(plan.rcutBits);
    for (uint32_t i = 0U; i < plan.atoms; ++i)
    {
        const uint32_t cnt = ScanSmallAtomNeighbors(fracUb, i, boxL, rCut, plan, dUb, iUb, sqUb);
        const uint64_t atomOff = static_cast<uint64_t>(b) * plan.atoms + i;
        EmitAtomSlots(idx, dist, num, atomOff * plan.kCap, atomOff, cnt, plan.kCap, iUb, dUb, nUb);
    }
}

__aicore__ inline uint32_t ComputeAxisCells(const float invL[9], uint32_t axis, float rCut, __ubuf__ float* sqUb)
{
    const float v0 = invL[axis];
    const float v1 = invL[3U + axis];
    const float v2 = invL[6U + axis];
    const float norm = HardwareSqrt(v0 * v0 + v1 * v1 + v2 * v2, sqUb);
    const float h = (norm > 0.0F) ? (1.0F / norm) : 0.0F;
    const int32_t nRaw = (rCut > 0.0F) ? FloorF32(h / rCut) : 1;
    if (nRaw < 1)
    {
        return 1U;
    }
    return (static_cast<uint32_t>(nRaw) > kMaxGridDim) ? kMaxGridDim : static_cast<uint32_t>(nRaw);
}

__aicore__ inline int32_t WrapCell(int32_t v, int32_t n) { return (n > 0) ? (((v % n) + n) % n) : 0; }

__aicore__ inline void BuildCellList(GM_ADDR pos, uint32_t b, uint32_t atoms, const float invL[9], uint32_t nx,
                                     uint32_t ny, uint32_t nz, __gm__ float* fracGm, __gm__ int32_t* cellGm,
                                     __gm__ int32_t* cntGm, __gm__ int32_t* startGm, __gm__ int32_t* curGm,
                                     __gm__ int32_t* listGm)
{
    const uint32_t numCells = nx * ny * nz;
    for (uint32_t c = 0U; c < numCells; ++c)
    {
        cntGm[c] = 0;
    }
    const int32_t nxI = static_cast<int32_t>(nx);
    const int32_t nyI = static_cast<int32_t>(ny);
    const int32_t nzI = static_cast<int32_t>(nz);
    const __gm__ float* posB = reinterpret_cast<const __gm__ float*>(pos) + static_cast<uint64_t>(b) * atoms * 3U;
    for (uint32_t i = 0U; i < atoms; ++i)
    {
        const float px = posB[i * 3U + 0U];
        const float py = posB[i * 3U + 1U];
        const float pz = posB[i * 3U + 2U];
        const float fx = px * invL[0] + py * invL[3] + pz * invL[6];
        const float fy = px * invL[1] + py * invL[4] + pz * invL[7];
        const float fz = px * invL[2] + py * invL[5] + pz * invL[8];
        fracGm[i * 3U + 0U] = fx;
        fracGm[i * 3U + 1U] = fy;
        fracGm[i * 3U + 2U] = fz;
        const int32_t cx = WrapCell(FloorF32(fx * static_cast<float>(nxI)), nxI);
        const int32_t cy = WrapCell(FloorF32(fy * static_cast<float>(nyI)), nyI);
        const int32_t cz = WrapCell(FloorF32(fz * static_cast<float>(nzI)), nzI);
        const int32_t cid = (cx * nyI + cy) * nzI + cz;
        cellGm[i] = cid;
        cntGm[cid] += 1;
    }
    int32_t run = 0;
    for (uint32_t c = 0U; c < numCells; ++c)
    {
        startGm[c] = run;
        curGm[c] = run;
        run += cntGm[c];
    }
    startGm[numCells] = run;
    for (uint32_t i = 0U; i < atoms; ++i)
    {
        const int32_t cid = cellGm[i];
        const int32_t dstPos = curGm[cid];
        curGm[cid] = dstPos + 1;
        listGm[dstPos] = static_cast<int32_t>(i);
    }
}

__aicore__ inline void ScanOneCell(uint32_t i, float fx, float fy, float fz, int32_t tgt, float rCut, float rCut2,
                                   const float boxL[9], const __gm__ float* fracGm, const __gm__ int32_t* startGm,
                                   const __gm__ int32_t* listGm, uint32_t kCap, uint32_t* cnt, __ubuf__ float* dUb,
                                   __ubuf__ int32_t* iUb, __ubuf__ float* sqUb)
{
    for (int32_t p = startGm[tgt]; p < startGm[tgt + 1]; ++p)
    {
        const uint32_t j = static_cast<uint32_t>(listGm[p]);
        if (j == i)
        {
            continue;
        }
        const float d2 = MinImageDistSq(fx, fy, fz, fracGm[j * 3U], fracGm[j * 3U + 1U], fracGm[j * 3U + 2U], boxL);
        if (d2 < rCut2)
        {
            const float d = HardwareSqrt(d2, sqUb);
            if (d < rCut)
            {
                InsertTopK(d, static_cast<int32_t>(j), kCap, cnt, dUb, iUb);
            }
        }
    }
}

__aicore__ inline void SearchAtomCells(uint32_t i, int32_t cid, uint32_t nx, uint32_t ny, uint32_t nz, float rCut,
                                       const float boxL[9], const __gm__ float* fracGm, const __gm__ int32_t* startGm,
                                       const __gm__ int32_t* listGm, uint32_t kCap, uint32_t* cnt, __ubuf__ float* dUb,
                                       __ubuf__ int32_t* iUb, __ubuf__ float* sqUb)
{
    const int32_t nxI = static_cast<int32_t>(nx);
    const int32_t nyI = static_cast<int32_t>(ny);
    const int32_t nzI = static_cast<int32_t>(nz);
    const int32_t cz = (nzI > 0) ? (cid % nzI) : 0;
    const int32_t cxy = (nzI > 0) ? (cid / nzI) : 0;
    const int32_t cy = (nyI > 0) ? (cxy % nyI) : 0;
    const int32_t cx = (nyI > 0) ? (cxy / nyI) : 0;
    const float fx = fracGm[i * 3U + 0U];
    const float fy = fracGm[i * 3U + 1U];
    const float fz = fracGm[i * 3U + 2U];
    const float rCut2 = rCut * rCut;
    const int32_t oxLo = (nxI <= 2) ? 0 : -1;
    const int32_t oxHi = (nxI == 1) ? 0 : 1;
    const int32_t oyLo = (nyI <= 2) ? 0 : -1;
    const int32_t oyHi = (nyI == 1) ? 0 : 1;
    const int32_t ozLo = (nzI <= 2) ? 0 : -1;
    const int32_t ozHi = (nzI == 1) ? 0 : 1;
    for (int32_t ox = oxLo; ox <= oxHi; ++ox)
    {
        const int32_t tx = WrapCell(cx + ox, nxI);
        for (int32_t oy = oyLo; oy <= oyHi; ++oy)
        {
            const int32_t ty = WrapCell(cy + oy, nyI);
            for (int32_t oz = ozLo; oz <= ozHi; ++oz)
            {
                const int32_t tz = WrapCell(cz + oz, nzI);
                const int32_t tgt = (tx * nyI + ty) * nzI + tz;
                ScanOneCell(i, fx, fy, fz, tgt, rCut, rCut2, boxL, fracGm, startGm, listGm, kCap, cnt, dUb, iUb, sqUb);
            }
        }
    }
}

__aicore__ inline void RunCellListBatch(GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
                                        __gm__ uint8_t* wsBase, uint32_t b, const KernelTiling& plan)
{
    __ubuf__ float* boxUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* dUb = reinterpret_cast<__ubuf__ float*>(256U);
    __ubuf__ int32_t* iUb = reinterpret_cast<__ubuf__ int32_t*>(1024U);
    __ubuf__ int32_t* nUb = reinterpret_cast<__ubuf__ int32_t*>(1792U);
    __ubuf__ float* sqUb = reinterpret_cast<__ubuf__ float*>(2048U);

    LoadF32(boxUb, reinterpret_cast<__gm__ float*>(box) + static_cast<uint64_t>(b) * 9U, 9U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float boxL[9];
    float invL[9];
    for (uint32_t k = 0U; k < 9U; ++k)
    {
        boxL[k] = boxUb[k];
    }
    InvertBox3x3(boxL, invL);

    const float rCut = BitsToFloat(plan.rcutBits);
    const uint32_t nx = ComputeAxisCells(invL, 0U, rCut, sqUb);
    const uint32_t ny = ComputeAxisCells(invL, 1U, rCut, sqUb);
    const uint32_t nz = ComputeAxisCells(invL, 2U, rCut, sqUb);

    const uint32_t fracB = Align64(plan.atoms * 3U * 4U);
    const uint32_t atomB = Align64(plan.atoms * 4U);
    const uint32_t cellB = Align64((kMaxCells + 1U) * 4U);
    __gm__ float* fracGm = reinterpret_cast<__gm__ float*>(wsBase);
    __gm__ int32_t* cellGm = reinterpret_cast<__gm__ int32_t*>(wsBase + fracB);
    __gm__ int32_t* listGm = reinterpret_cast<__gm__ int32_t*>(wsBase + fracB + atomB);
    __gm__ int32_t* cntGm = reinterpret_cast<__gm__ int32_t*>(wsBase + fracB + atomB * 2U);
    __gm__ int32_t* startGm = reinterpret_cast<__gm__ int32_t*>(wsBase + fracB + atomB * 2U + cellB);
    __gm__ int32_t* curGm = reinterpret_cast<__gm__ int32_t*>(wsBase + fracB + atomB * 2U + cellB * 2U);

    BuildCellList(pos, b, plan.atoms, invL, nx, ny, nz, fracGm, cellGm, cntGm, startGm, curGm, listGm);
    for (uint32_t i = 0U; i < plan.atoms; ++i)
    {
        uint32_t cnt = 0U;
        SearchAtomCells(i, cellGm[i], nx, ny, nz, rCut, boxL, fracGm, startGm, listGm, plan.kCap, &cnt, dUb, iUb, sqUb);
        const uint64_t atomOff = static_cast<uint64_t>(b) * plan.atoms + i;
        EmitAtomSlots(idx, dist, num, atomOff * plan.kCap, atomOff, cnt, plan.kCap, iUb, dUb, nUb);
    }
}

__aicore__ inline void RunNeighborList(GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
                                       GM_ADDR workspace, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t b0 = (cores > 0U) ? ((plan.batch * core) / cores) : 0U;
    const uint32_t b1 = (cores > 0U) ? ((plan.batch * (core + 1U)) / cores) : 0U;
    __gm__ uint8_t* wsCore =
        reinterpret_cast<__gm__ uint8_t*>(workspace) + static_cast<uint64_t>(core) * plan.wsPerCoreBytes;
    for (uint32_t b = b0; b < b1; ++b)
    {
        if (plan.pathKey == kSmallResident)
        {
            RunSmallBatch(pos, box, idx, dist, num, b, plan);
        }
        else
        {
            RunCellListBatch(pos, box, idx, dist, num, wsCore, b, plan);
        }
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteNeighborList(GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
                                           GM_ADDR workspace, const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    RunNeighborList(pos, box, idx, dist, num, workspace, plan);
#else
    (void)pos;
    (void)box;
    (void)idx;
    (void)dist;
    (void)num;
    (void)workspace;
    (void)plan;
#endif
}

}  // namespace nl_impl

#ifndef NEIGHBOR_LIST_PBC_FIXED_K_OPP

extern "C" __global__ __aicore__ void neighbor_list_pbc_fixed_k_kernel(GM_ADDR pos, GM_ADDR box, GM_ADDR idx,
                                                                       GM_ADDR dist, GM_ADDR num, GM_ADDR workspace,
                                                                       GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const nl_impl::KernelTiling plan =
        nl_impl::LoadKernelTiling(reinterpret_cast<const __gm__ nl_impl::KernelTiling*>(tiling));
    nl_impl::ExecuteNeighborList(pos, box, idx, dist, num, workspace, plan);
}

extern "C" void neighbor_list_pbc_fixed_k_kernel_do(uint32_t blockDim, void* stream, const uint8_t* pos,
                                                    const uint8_t* box, uint8_t* idx, uint8_t* dist, uint8_t* num,
                                                    uint8_t* workspace, const uint8_t* tiling)
{
    neighbor_list_pbc_fixed_k_kernel<<<blockDim, nullptr, stream>>>(
        const_cast<uint8_t*>(pos), const_cast<uint8_t*>(box), idx, dist, num, workspace, const_cast<uint8_t*>(tiling));
}

#endif  // NEIGHBOR_LIST_PBC_FIXED_K_OPP
