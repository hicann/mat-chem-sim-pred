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

namespace sgemm_fp16_impl
{

using namespace AscendC;

constexpr uint32_t kFlagVecDone = 4U;
constexpr uint32_t kFlagCubeDone = 5U;

struct KernelTiling
{
    uint32_t batch, m, n, k;
    uint32_t sA, sB, transA, transB;
    uint32_t blockDim, reserved;
};

union F32Bits
{
    float f;
    uint32_t u;
};

__aicore__ inline uint32_t Align16(uint32_t v)
{
    return (v + 15U) & ~15U;
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline float Pow2F32(int32_t expShift)
{
    F32Bits b{};
    b.u = static_cast<uint32_t>(127 + expShift) << 23;
    return b.f;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.batch = raw->batch;
    plan.m = raw->m;
    plan.n = raw->n;
    plan.k = raw->k;
    plan.sA = raw->sA;
    plan.sB = raw->sB;
    plan.transA = raw->transA;
    plan.transB = raw->transB;
    plan.blockDim = raw->blockDim;
    plan.reserved = raw->reserved;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void SplitChunkToHalfPair(__gm__ float* srcBase, __gm__ half* dstH, __gm__ half* dstL,
                                            uint32_t r, uint32_t c0, uint32_t cnt, uint32_t rowDim, uint32_t colDim,
                                            bool colMajor, float scale, __ubuf__ float* inUb, __ubuf__ half* hUb,
                                            __ubuf__ half* lUb)
{
    for (uint32_t i = 0U; i < cnt; ++i)
    {
        const uint32_t c = c0 + i;
        float v = 0.0F;
        if (r < rowDim && c < colDim)
        {
            const uint64_t off = colMajor ? (static_cast<uint64_t>(c) * rowDim + r)
                                          : (static_cast<uint64_t>(r) * colDim + c);
            copy_gm_to_ubuf_align_b32(inUb, srcBase + off, 0, 1, 4U, 0, 0, 0, 0);
            pipe_barrier(PIPE_ALL);
            v = inUb[0] * scale;
        }
        const half vh = static_cast<half>(v);
        hUb[i] = vh;
        lUb[i] = static_cast<half>(v - static_cast<float>(vh));
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b16(dstH, hUb, 0, 1, cnt * 2U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b16(dstL, lUb, 0, 1, cnt * 2U, 0, 0, 0, 0);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void SplitMatrixToHalfPair(__gm__ float* srcGm, __gm__ half* outH, __gm__ half* outL,
                                             uint32_t batch, uint32_t rowDim, uint32_t colDim, bool colMajor,
                                             float scale, __ubuf__ float* inUb, __ubuf__ half* hUb, __ubuf__ half* lUb)
{
    const uint32_t r16 = Align16(rowDim);
    const uint32_t c16 = Align16(colDim);
    const uint64_t bInStride = static_cast<uint64_t>(rowDim) * colDim;
    const uint64_t bOutStride = static_cast<uint64_t>(r16) * c16;
    for (uint32_t b = 0U; b < batch; ++b)
    {
        __gm__ float* srcB = srcGm + static_cast<uint64_t>(b) * bInStride;
        for (uint32_t r = 0U; r < r16; ++r)
        {
            for (uint32_t c0 = 0U; c0 < c16; c0 += 256U)
            {
                const uint32_t cnt = MinU32(256U, c16 - c0);
                const uint64_t oOff = static_cast<uint64_t>(b) * bOutStride + static_cast<uint64_t>(r) * c16 + c0;
                SplitChunkToHalfPair(srcB, outH + oOff, outL + oOff, r, c0, cnt, rowDim, colDim, colMajor, scale, inUb,
                                     hUb, lUb);
            }
        }
    }
}

__aicore__ inline void SplitA(__gm__ float* aGm, __gm__ half* aH, __gm__ half* aL, const KernelTiling& plan,
                              float scaleA, __ubuf__ float* inUb, __ubuf__ half* hUb, __ubuf__ half* lUb)
{
    SplitMatrixToHalfPair(aGm, aH, aL, plan.batch, plan.m, plan.k, (plan.transA != 0U), scaleA, inUb, hUb, lUb);
}

__aicore__ inline void SplitB(__gm__ float* bGm, __gm__ half* bH, __gm__ half* bL, const KernelTiling& plan,
                              float scaleB, __ubuf__ float* inUb, __ubuf__ half* hUb, __ubuf__ half* lUb)
{
    SplitMatrixToHalfPair(bGm, bH, bL, plan.batch, plan.n, plan.k, (plan.transB == 0U), scaleB, inUb, hUb, lUb);
}

__aicore__ inline void ScaleOutput(__gm__ float* cGm, uint64_t totalElems, float invScale, uint32_t subIdx,
                                   __ubuf__ float* buf)
{
    const uint64_t midRaw = ((totalElems + 1ULL) / 2ULL + 15ULL) & ~15ULL;
    const uint64_t halfElems = (midRaw < totalElems) ? midRaw : totalElems;
    const uint64_t start = (subIdx == 0U) ? 0ULL : halfElems;
    const uint64_t end = (subIdx == 0U) ? halfElems : totalElems;
    for (uint64_t p = start; p < end; p += 1024ULL)
    {
        const uint32_t cnt = static_cast<uint32_t>((end - p < 1024ULL) ? (end - p) : 1024ULL);
        copy_gm_to_ubuf_align_b32(buf, cGm + p, 0, 1, cnt * 4U, 0, 0, 0, 0);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            buf[i] *= invScale;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(cGm + p, buf, 0, 1, cnt * 4U, 0, 0, 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void RunVecPhase(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, const KernelTiling& plan)
{
    const uint32_t m16 = Align16(plan.m);
    const uint32_t n16 = Align16(plan.n);
    const uint32_t k16 = Align16(plan.k);
    const uint64_t aHalfElems = static_cast<uint64_t>(plan.batch) * m16 * k16;
    const uint64_t bHalfElems = static_cast<uint64_t>(plan.batch) * n16 * k16;
    __gm__ half* aH = reinterpret_cast<__gm__ half*>(workspace);
    __gm__ half* aL = aH + aHalfElems;
    __gm__ half* bH = aL + aHalfElems;
    __gm__ half* bL = bH + bHalfElems;

    __ubuf__ float* inUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ half* hUb = reinterpret_cast<__ubuf__ half*>(4096U);
    __ubuf__ half* lUb = reinterpret_cast<__ubuf__ half*>(8192U);

    const uint32_t subIdx = GetSubBlockIdx();
    if (subIdx == 0U)
    {
        SplitA(reinterpret_cast<__gm__ float*>(a), aH, aL, plan, Pow2F32(static_cast<int32_t>(plan.sA)), inUb, hUb,
               lUb);
    }
    else
    {
        SplitB(reinterpret_cast<__gm__ float*>(b), bH, bL, plan, Pow2F32(static_cast<int32_t>(plan.sB)), inUb, hUb,
               lUb);
    }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagVecDone);
    AscendC::CrossCoreWaitFlag<2>(kFlagCubeDone);
    const float invScale = Pow2F32(-static_cast<int32_t>(plan.sA + plan.sB));
    const uint64_t totalC = static_cast<uint64_t>(plan.batch) * plan.m * plan.n;
    ScaleOutput(reinterpret_cast<__gm__ float*>(c), totalC, invScale, subIdx, inUb);
}

#endif

#ifdef __DAV_C220_CUBE__

__aicore__ inline void LoadTile16x16Half(__cbuf__ half* dst, __gm__ half* src, uint32_t stride)
{
    copy_gm_to_cbuf_multi_nd2nz_b16(dst, src, 0, 1, 16, 16, 0, stride, 16, 1, 0);
}

__aicore__ inline void AccumulateTilePair(__cbuf__ half* aL1, __cbuf__ half* bL1, __ca__ half* aL0, __cb__ half* bL0,
                                          __cc__ float* cL0, bool first)
{
    load_cbuf_to_ca(aL0, aL1, 0, 1, 1, 0, 0, false, inc);
    load_cbuf_to_cb(bL0, bL1, 0, 1, 1, 0, 0, false, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(cL0, aL0, bL0, 16, 16, 16, 0, 0, 0, first);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
}

__aicore__ inline void RunCubeOutputTile(__gm__ half* aH, __gm__ half* aL, __gm__ half* bH, __gm__ half* bL,
                                         __gm__ float* cGm, uint64_t aBase, uint64_t bBase, uint64_t cBase,
                                         uint32_t m0, uint32_t n0, const KernelTiling& plan, uint32_t k16)
{
    __cbuf__ half* aHL1 = reinterpret_cast<__cbuf__ half*>(0U);
    __cbuf__ half* aLL1 = reinterpret_cast<__cbuf__ half*>(1024U);
    __cbuf__ half* bHL1 = reinterpret_cast<__cbuf__ half*>(2048U);
    __cbuf__ half* bLL1 = reinterpret_cast<__cbuf__ half*>(3072U);
    __ca__ half* aL0 = reinterpret_cast<__ca__ half*>(0U);
    __cb__ half* bL0 = reinterpret_cast<__cb__ half*>(0U);
    __cc__ float* cL0 = reinterpret_cast<__cc__ float*>(0U);

    for (uint32_t k0 = 0U; k0 < k16; k0 += 16U)
    {
        const uint64_t aOff = aBase + static_cast<uint64_t>(m0) * k16 + k0;
        const uint64_t bOff = bBase + static_cast<uint64_t>(n0) * k16 + k0;
        LoadTile16x16Half(aHL1, aH + aOff, k16);
        LoadTile16x16Half(aLL1, aL + aOff, k16);
        LoadTile16x16Half(bHL1, bH + bOff, k16);
        LoadTile16x16Half(bLL1, bL + bOff, k16);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        AccumulateTilePair(aHL1, bHL1, aL0, bL0, cL0, (k0 == 0U));
        AccumulateTilePair(aHL1, bLL1, aL0, bL0, cL0, false);
        AccumulateTilePair(aLL1, bHL1, aL0, bL0, cL0, false);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
    const uint32_t curM = MinU32(16U, plan.m - m0);
    const uint32_t curN = MinU32(16U, plan.n - n0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_gm(cGm + cBase + static_cast<uint64_t>(m0) * plan.n + n0, cL0, 0, curN, curM, plan.n, 16, 0,
                         QuantMode_t::NoQuant, 0, false, true);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

__aicore__ inline void RunCubePhase(GM_ADDR c, GM_ADDR workspace, const KernelTiling& plan)
{
    AscendC::CrossCoreWaitFlag<2>(kFlagVecDone);
    const uint32_t m16 = Align16(plan.m);
    const uint32_t n16 = Align16(plan.n);
    const uint32_t k16 = Align16(plan.k);
    const uint64_t aStride = static_cast<uint64_t>(m16) * k16;
    const uint64_t bStride = static_cast<uint64_t>(n16) * k16;
    const uint64_t cStride = static_cast<uint64_t>(plan.m) * plan.n;
    __gm__ half* aH = reinterpret_cast<__gm__ half*>(workspace);
    __gm__ half* aL = aH + static_cast<uint64_t>(plan.batch) * aStride;
    __gm__ half* bH = aL + static_cast<uint64_t>(plan.batch) * aStride;
    __gm__ half* bL = bH + static_cast<uint64_t>(plan.batch) * bStride;
    __gm__ float* cGm = reinterpret_cast<__gm__ float*>(c);
    set_nd_para(1);
    for (uint32_t b = 0U; b < plan.batch; ++b)
    {
        for (uint32_t m0 = 0U; m0 < plan.m; m0 += 16U)
        {
            for (uint32_t n0 = 0U; n0 < plan.n; n0 += 16U)
            {
                RunCubeOutputTile(aH, aL, bH, bL, cGm, static_cast<uint64_t>(b) * aStride,
                                  static_cast<uint64_t>(b) * bStride, static_cast<uint64_t>(b) * cStride, m0, n0, plan,
                                  k16);
            }
        }
    }
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagCubeDone);
}

#endif

__aicore__ inline void ExecuteSgemmFp16Cube(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const KernelTiling plan = LoadKernelTiling(reinterpret_cast<const __gm__ KernelTiling*>(tiling));
#ifdef __DAV_C220_VEC__
    RunVecPhase(a, b, c, workspace, plan);
#elif defined(__DAV_C220_CUBE__)
    (void)a;
    (void)b;
    RunCubePhase(c, workspace, plan);
#else
    (void)a;
    (void)b;
    (void)c;
    (void)workspace;
    (void)plan;
#endif
}

}  // namespace sgemm_fp16_impl

#ifndef SGEMM_FP16_CUBE_OPP
extern "C" __global__ __aicore__ void sgemm_fp16_cube_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace,
                                                             GM_ADDR tiling)
{
    sgemm_fp16_impl::ExecuteSgemmFp16Cube(a, b, c, workspace, tiling);
}

#ifndef __CCE_KT_TEST__
extern "C" void sgemm_fp16_cube_do(uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* c,
                                   uint8_t* workspace, uint8_t* tiling)
{
    sgemm_fp16_cube_kernel<<<blockDim, nullptr, stream>>>(a, b, c, workspace, tiling);
}
#endif
#endif
