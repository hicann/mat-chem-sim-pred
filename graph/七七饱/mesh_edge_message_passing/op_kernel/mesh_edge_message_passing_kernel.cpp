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

namespace memp_impl
{

using namespace AscendC;

constexpr uint32_t kWeightCapFloats = 24576U;
constexpr uint32_t kEdgeIdxChunk = 2048U;
constexpr uint32_t kZeroChunkFloats = 2048U;
constexpr uint32_t kNodeShardGran = 16U;

struct KernelTiling
{
    uint32_t numNodes, numEdges, dimNode, dimEdge;
    uint32_t act, residual, blockDim, reserved;
};

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline uint32_t Align8(uint32_t n)
{
    return (n + 7U) & ~7U;
}

__aicore__ inline uint32_t AlignSlice(uint32_t total, uint32_t core, uint32_t cores, uint32_t gran)
{
    const uint32_t chunks = (gran > 0U) ? ((total + gran - 1U) / gran) : 0U;
    const uint32_t cIdx = (cores > 0U) ? static_cast<uint32_t>((static_cast<uint64_t>(chunks) * core) / cores) : 0U;
    const uint32_t pos = cIdx * gran;
    return (pos < total) ? pos : total;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.numNodes = raw->numNodes;
    plan.numEdges = raw->numEdges;
    plan.dimNode = raw->dimNode;
    plan.dimEdge = raw->dimEdge;
    plan.act = raw->act;
    plan.residual = raw->residual;
    plan.blockDim = raw->blockDim;
    plan.reserved = raw->reserved;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreF32(__gm__ float* dst, __ubuf__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void LoadI32(__ubuf__ int32_t* dst, __gm__ int32_t* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void SetLaneMask(uint32_t lanes)
{
    set_mask_norm();
    const uint64_t lo = (lanes >= 64U) ? ~0ULL : ((1ULL << lanes) - 1ULL);
    set_vector_mask(0ULL, lo);
}

__aicore__ inline void VecAxpy(__ubuf__ float* acc, __ubuf__ float* wRow, __ubuf__ float* tmp, float alpha,
                               uint32_t count)
{
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vmuls(tmp, wRow, alpha, static_cast<uint8_t>(full), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(acc, acc, tmp, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        const uint32_t off = full << 6;
        SetLaneMask(tail);
        vmuls(tmp + off, wRow + off, alpha, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(acc + off, acc + off, tmp + off, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void VecAddInPlace(__ubuf__ float* dst, __ubuf__ float* rhs, uint32_t count)
{
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vadd(dst, dst, rhs, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        const uint32_t off = full << 6;
        SetLaneMask(tail);
        vadd(dst + off, dst + off, rhs + off, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void VecCopy(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count)
{
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    float zeroVal = 0.0F;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vadds(dst, src, zeroVal, static_cast<uint8_t>(full), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        const uint32_t off = full << 6;
        SetLaneMask(tail);
        vadds(dst + off, src + off, zeroVal, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void ApplyRelu(__ubuf__ float* acc, uint32_t count)
{
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    float zeroVal = 0.0F;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vmaxs(acc, acc, zeroVal, static_cast<uint8_t>(full), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        const uint32_t off = full << 6;
        SetLaneMask(tail);
        vmaxs(acc + off, acc + off, zeroVal, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void ApplyTanh(__ubuf__ float* acc, __ubuf__ float* expBuf, uint32_t count)
{
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (uint32_t i = 0U; i < count; ++i)
    {
        const float x = acc[i];
        const float ax = (x < 0.0F) ? -x : x;
        const float clamped = (ax > 10.0F) ? 10.0F : ax;
        expBuf[i] = -2.0F * clamped;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    const uint32_t full = count >> 6;
    const uint32_t tail = count & 63U;
    if (full > 0U)
    {
        SetLaneMask(64U);
        vexp(expBuf, expBuf, static_cast<uint8_t>(full), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (tail > 0U)
    {
        const uint32_t off = full << 6;
        SetLaneMask(tail);
        vexp(expBuf + off, expBuf + off, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    for (uint32_t i = 0U; i < count; ++i)
    {
        const float x = acc[i];
        const float ax = (x < 0.0F) ? -x : x;
        if (ax <= 0.03125F)
        {
            const float x2 = x * x;
            acc[i] = x * (1.0F + x2 * ((-1.0F / 3.0F) + x2 * (2.0F / 15.0F)));
        }
        else
        {
            const float e = expBuf[i];
            const float mag = (1.0F - e) / (1.0F + e);
            acc[i] = (x < 0.0F) ? -mag : mag;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
}

__aicore__ inline void LoadWeightRows(__ubuf__ float* wUb, __gm__ float* wGm, uint32_t k0, uint32_t curK,
                                      uint32_t outW, uint32_t wStride)
{
    if (outW == wStride)
    {
        LoadF32(wUb, wGm + static_cast<uint64_t>(k0) * outW, curK * outW);
    }
    else
    {
        for (uint32_t r = 0U; r < curK; ++r)
        {
            LoadF32(wUb + r * wStride, wGm + static_cast<uint64_t>(k0 + r) * outW, outW);
        }
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ProjectRow(__ubuf__ float* inUb, __ubuf__ float* wUb, __ubuf__ float* biasUb,
                                  __ubuf__ float* accUb, __ubuf__ float* tmpUb, __gm__ float* wGm, uint32_t inW,
                                  uint32_t outW, uint32_t wStride, bool weightResident)
{
    VecCopy(accUb, biasUb, outW);
    if (weightResident)
    {
        for (uint32_t k = 0U; k < inW; ++k)
        {
            VecAxpy(accUb, wUb + k * wStride, tmpUb, inUb[k], outW);
        }
        return;
    }
    const uint32_t kTile = (wStride > 0U) ? (kWeightCapFloats / wStride) : 1U;
    const uint32_t step = (kTile > 0U) ? kTile : 1U;
    for (uint32_t k0 = 0U; k0 < inW; k0 += step)
    {
        const uint32_t curK = MinU32(step, inW - k0);
        LoadWeightRows(wUb, wGm, k0, curK, outW, wStride);
        for (uint32_t r = 0U; r < curK; ++r)
        {
            VecAxpy(accUb, wUb + r * wStride, tmpUb, inUb[k0 + r], outW);
        }
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void ZeroAggSlice(__gm__ float* aggGm, uint32_t n0, uint32_t n1, uint32_t de, __ubuf__ float* zeroUb)
{
    const uint64_t total = static_cast<uint64_t>(n1 - n0) * de;
    if (total == 0ULL)
    {
        return;
    }
    float z = 0.0F;
    SetLaneMask(64U);
    vector_dup(zeroUb, z, static_cast<uint8_t>(kZeroChunkFloats >> 6), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint64_t base = static_cast<uint64_t>(n0) * de;
    for (uint64_t pos = 0ULL; pos < total; pos += kZeroChunkFloats)
    {
        const uint32_t chunk =
            static_cast<uint32_t>((total - pos < kZeroChunkFloats) ? (total - pos) : kZeroChunkFloats);
        StoreF32(aggGm + base + pos, zeroUb, chunk);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ProcessSingleEdge(GM_ADDR node, GM_ADDR edgeAttr, GM_ADDR we, GM_ADDR edgeOut,
                                         __gm__ float* aggGm, uint32_t e, uint32_t s, uint32_t d,
                                         const KernelTiling& plan, bool wRes, uint32_t wStride, __ubuf__ float* wUb,
                                         __ubuf__ float* biasUb, __ubuf__ float* inUb, __ubuf__ float* accUb,
                                         __ubuf__ float* tmpUb, __ubuf__ float* tanhUb, __ubuf__ float* aggUb)
{
    const uint32_t dn = plan.dimNode;
    const uint32_t de = plan.dimEdge;
    __gm__ float* nodeGm = reinterpret_cast<__gm__ float*>(node);
    __gm__ float* eaGm = reinterpret_cast<__gm__ float*>(edgeAttr);
    LoadF32(inUb, nodeGm + static_cast<uint64_t>(s) * dn, dn);
    LoadF32(tmpUb, nodeGm + static_cast<uint64_t>(d) * dn, dn);
    pipe_barrier(PIPE_ALL);
    for (uint32_t i = 0U; i < dn; ++i)
    {
        inUb[dn + i] = tmpUb[i];
    }
    LoadF32(tmpUb, eaGm + static_cast<uint64_t>(e) * de, de);
    pipe_barrier(PIPE_ALL);
    for (uint32_t i = 0U; i < de; ++i)
    {
        inUb[2U * dn + i] = tmpUb[i];
    }

    ProjectRow(inUb, wUb, biasUb, accUb, tmpUb, reinterpret_cast<__gm__ float*>(we), 2U * dn + de, de, wStride, wRes);
    if (plan.act == 0U)
    {
        ApplyRelu(accUb, de);
    }
    else
    {
        ApplyTanh(accUb, tanhUb, de);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    StoreF32(reinterpret_cast<__gm__ float*>(edgeOut) + static_cast<uint64_t>(e) * de, accUb, de);

    LoadF32(aggUb, aggGm + static_cast<uint64_t>(d) * de, de);
    pipe_barrier(PIPE_ALL);
    VecAddInPlace(aggUb, accUb, de);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    StoreF32(aggGm + static_cast<uint64_t>(d) * de, aggUb, de);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunEdgePass(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr, GM_ADDR we, GM_ADDR be,
                                   GM_ADDR edgeOut, __gm__ float* aggGm, uint32_t n0, uint32_t n1,
                                   const KernelTiling& plan)
{
    __ubuf__ float* wUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* biasUb = reinterpret_cast<__ubuf__ float*>(98304U);
    __ubuf__ float* inUb = reinterpret_cast<__ubuf__ float*>(99328U);
    __ubuf__ float* accUb = reinterpret_cast<__ubuf__ float*>(102400U);
    __ubuf__ float* tmpUb = reinterpret_cast<__ubuf__ float*>(103424U);
    __ubuf__ float* tanhUb = reinterpret_cast<__ubuf__ float*>(104448U);
    __ubuf__ float* aggUb = reinterpret_cast<__ubuf__ float*>(108544U);
    __ubuf__ int32_t* srcUb = reinterpret_cast<__ubuf__ int32_t*>(109568U);
    __ubuf__ int32_t* dstUb = reinterpret_cast<__ubuf__ int32_t*>(117760U);

    ZeroAggSlice(aggGm, n0, n1, plan.dimEdge, wUb);
    const uint32_t inW = 2U * plan.dimNode + plan.dimEdge;
    const uint32_t wStride = Align8(plan.dimEdge);
    const bool wRes = (inW * wStride) <= kWeightCapFloats;
    LoadF32(biasUb, reinterpret_cast<__gm__ float*>(be), plan.dimEdge);
    if (wRes)
    {
        LoadWeightRows(wUb, reinterpret_cast<__gm__ float*>(we), 0U, inW, plan.dimEdge, wStride);
    }
    else
    {
        pipe_barrier(PIPE_ALL);
    }

    __gm__ int32_t* idxGm = reinterpret_cast<__gm__ int32_t*>(edgeIndex);
    for (uint32_t e0 = 0U; e0 < plan.numEdges; e0 += kEdgeIdxChunk)
    {
        const uint32_t cnt = MinU32(kEdgeIdxChunk, plan.numEdges - e0);
        LoadI32(srcUb, idxGm + e0, cnt);
        LoadI32(dstUb, idxGm + plan.numEdges + e0, cnt);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            const int32_t sv = srcUb[i];
            const int32_t dv = dstUb[i];
            if (sv >= 0 && dv >= 0 && static_cast<uint32_t>(sv) < plan.numNodes &&
                static_cast<uint32_t>(dv) >= n0 && static_cast<uint32_t>(dv) < n1)
            {
                ProcessSingleEdge(node, edgeAttr, we, edgeOut, aggGm, e0 + i, static_cast<uint32_t>(sv),
                                  static_cast<uint32_t>(dv), plan, wRes, wStride, wUb, biasUb, inUb, accUb, tmpUb,
                                  tanhUb, aggUb);
            }
        }
    }
}

__aicore__ inline void ProcessSingleNode(GM_ADDR node, GM_ADDR wn, GM_ADDR nodeOut, __gm__ float* aggGm, uint32_t n,
                                         const KernelTiling& plan, bool wRes, uint32_t wStride, __ubuf__ float* wUb,
                                         __ubuf__ float* biasUb, __ubuf__ float* inUb, __ubuf__ float* accUb,
                                         __ubuf__ float* tmpUb, __ubuf__ float* tanhUb)
{
    const uint32_t dn = plan.dimNode;
    const uint32_t de = plan.dimEdge;
    LoadF32(inUb, reinterpret_cast<__gm__ float*>(node) + static_cast<uint64_t>(n) * dn, dn);
    LoadF32(tmpUb, aggGm + static_cast<uint64_t>(n) * de, de);
    pipe_barrier(PIPE_ALL);
    for (uint32_t i = 0U; i < de; ++i)
    {
        inUb[dn + i] = tmpUb[i];
    }
    ProjectRow(inUb, wUb, biasUb, accUb, tmpUb, reinterpret_cast<__gm__ float*>(wn), dn + de, dn, wStride, wRes);
    if (plan.act == 0U)
    {
        ApplyRelu(accUb, dn);
    }
    else
    {
        ApplyTanh(accUb, tanhUb, dn);
    }
    if (plan.residual != 0U)
    {
        VecAddInPlace(accUb, inUb, dn);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    StoreF32(reinterpret_cast<__gm__ float*>(nodeOut) + static_cast<uint64_t>(n) * dn, accUb, dn);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunNodePass(GM_ADDR node, GM_ADDR wn, GM_ADDR bn, GM_ADDR nodeOut, __gm__ float* aggGm,
                                   uint32_t n0, uint32_t n1, const KernelTiling& plan)
{
    __ubuf__ float* wUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* biasUb = reinterpret_cast<__ubuf__ float*>(98304U);
    __ubuf__ float* inUb = reinterpret_cast<__ubuf__ float*>(99328U);
    __ubuf__ float* accUb = reinterpret_cast<__ubuf__ float*>(102400U);
    __ubuf__ float* tmpUb = reinterpret_cast<__ubuf__ float*>(103424U);
    __ubuf__ float* tanhUb = reinterpret_cast<__ubuf__ float*>(104448U);

    const uint32_t inW = plan.dimNode + plan.dimEdge;
    const uint32_t wStride = Align8(plan.dimNode);
    const bool wRes = (inW * wStride) <= kWeightCapFloats;
    LoadF32(biasUb, reinterpret_cast<__gm__ float*>(bn), plan.dimNode);
    if (wRes)
    {
        LoadWeightRows(wUb, reinterpret_cast<__gm__ float*>(wn), 0U, inW, plan.dimNode, wStride);
    }
    else
    {
        pipe_barrier(PIPE_ALL);
    }
    for (uint32_t n = n0; n < n1; ++n)
    {
        ProcessSingleNode(node, wn, nodeOut, aggGm, n, plan, wRes, wStride, wUb, biasUb, inUb, accUb, tmpUb, tanhUb);
    }
}

#endif

__aicore__ inline void ExecuteMeshEdgeMessagePassing(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr, GM_ADDR we,
                                                     GM_ADDR be, GM_ADDR wn, GM_ADDR bn, GM_ADDR nodeOut,
                                                     GM_ADDR edgeOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const KernelTiling plan = LoadKernelTiling(reinterpret_cast<const __gm__ KernelTiling*>(tiling));
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U || plan.numNodes == 0U || plan.numEdges == 0U)
    {
        return;
    }
    const uint32_t n0 = (cores > 1U) ? AlignSlice(plan.numNodes, core, cores, kNodeShardGran) : 0U;
    const uint32_t n1 = (cores > 1U) ? AlignSlice(plan.numNodes, core + 1U, cores, kNodeShardGran) : plan.numNodes;
    if (n0 >= n1)
    {
        return;
    }
    __gm__ float* aggGm = reinterpret_cast<__gm__ float*>(workspace);
    RunEdgePass(node, edgeIndex, edgeAttr, we, be, edgeOut, aggGm, n0, n1, plan);
    RunNodePass(node, wn, bn, nodeOut, aggGm, n0, n1, plan);
#else
    (void)node;
    (void)edgeIndex;
    (void)edgeAttr;
    (void)we;
    (void)be;
    (void)wn;
    (void)bn;
    (void)nodeOut;
    (void)edgeOut;
    (void)workspace;
    (void)tiling;
#endif
}

}  // namespace memp_impl

#ifndef MESH_EDGE_MESSAGE_PASSING_OPP
extern "C" __global__ __aicore__ void mesh_edge_message_passing_kernel(GM_ADDR node, GM_ADDR edgeIndex,
                                                                       GM_ADDR edgeAttr, GM_ADDR we, GM_ADDR be,
                                                                       GM_ADDR wn, GM_ADDR bn, GM_ADDR nodeOut,
                                                                       GM_ADDR edgeOut, GM_ADDR workspace,
                                                                       GM_ADDR tiling)
{
    memp_impl::ExecuteMeshEdgeMessagePassing(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, workspace,
                                             tiling);
}

#ifndef __CCE_KT_TEST__
extern "C" void mesh_edge_message_passing_do(uint32_t blockDim, void* stream, uint8_t* node, uint8_t* edgeIndex,
                                             uint8_t* edgeAttr, uint8_t* we, uint8_t* be, uint8_t* wn, uint8_t* bn,
                                             uint8_t* nodeOut, uint8_t* edgeOut, uint8_t* workspace, uint8_t* tiling)
{
    mesh_edge_message_passing_kernel<<<blockDim, nullptr, stream>>>(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut,
                                                                    edgeOut, workspace, tiling);
}
#endif
#endif
