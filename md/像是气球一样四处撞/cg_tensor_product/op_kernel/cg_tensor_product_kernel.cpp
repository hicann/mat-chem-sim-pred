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

namespace cg_impl
{

using namespace AscendC;

constexpr uint32_t kMaxOutW = 25U;
constexpr uint32_t kMaxK = 49U;
constexpr uint32_t kMaxPathRows = 128U;
constexpr uint32_t kChunkRows = 128U;

struct KernelTiling
{
    uint32_t rows, numPaths, wLoDim, d1;
    uint32_t d2, aCols, bCols, outWidth, blockDim;
};

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.rows = raw->rows;
    plan.numPaths = raw->numPaths;
    plan.wLoDim = raw->wLoDim;
    plan.d1 = raw->d1;
    plan.d2 = raw->d2;
    plan.aCols = raw->aCols;
    plan.bCols = raw->bCols;
    plan.outWidth = raw->outWidth;
    plan.blockDim = raw->blockDim;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t cnt)
{
    if (cnt == 0U)
    {
        return;
    }
    if ((cnt & 7U) == 0U && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL))
    {
        copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline void LoadI32(__ubuf__ int32_t* dst, __gm__ int32_t* src, uint32_t cnt)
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
    if ((cnt & 7U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, cnt * 4U, 0, 0, 0, 0);
}

__aicore__ inline void FoldWeightsZeroOffset(GM_ADDR w, const __ubuf__ int32_t* pathUb, __ubuf__ float* wTmpUb,
                                             __ubuf__ float* wEffUb, const KernelTiling& plan)
{
    const uint32_t kDim = plan.d1 * plan.d2;
    const uint32_t effElems = plan.outWidth * kDim;
    for (uint32_t i = 0U; i < effElems; ++i)
    {
        wEffUb[i] = 0.0F;
    }
    const uint32_t pStride = plan.wLoDim * kDim;
    for (uint32_t p = 0U; p < plan.numPaths; ++p)
    {
        const uint32_t lo = static_cast<uint32_t>(pathUb[p * 4U + 0U]);
        const uint32_t oo = static_cast<uint32_t>(pathUb[p * 4U + 3U]);
        const uint32_t mOut = 2U * lo + 1U;
        const uint32_t copyCnt = mOut * kDim;
        LoadF32(wTmpUb, reinterpret_cast<__gm__ float*>(w) + static_cast<uint64_t>(p) * pStride, copyCnt);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t mo = 0U; mo < mOut; ++mo)
        {
            const uint32_t dstOff = (oo + mo) * kDim;
            const uint32_t srcOff = mo * kDim;
            for (uint32_t k = 0U; k < kDim; ++k)
            {
                wEffUb[dstOff + k] += wTmpUb[srcOff + k];
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void RunFoldedRows(GM_ADDR a, GM_ADDR b, GM_ADDR out, const __ubuf__ float* wEffUb, uint32_t r0,
                                     uint32_t r1, const KernelTiling& plan)
{
    __ubuf__ float* aUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* bUb = reinterpret_cast<__ubuf__ float*>(32768U);
    __ubuf__ float* outUb = reinterpret_cast<__ubuf__ float*>(65536U);
    const uint32_t kDim = plan.d1 * plan.d2;

    for (uint32_t pos = r0; pos < r1; pos += kChunkRows)
    {
        const uint32_t cnt = MinU32(kChunkRows, r1 - pos);
        LoadF32(aUb, reinterpret_cast<__gm__ float*>(a) + static_cast<uint64_t>(pos) * plan.aCols, cnt * plan.aCols);
        LoadF32(bUb, reinterpret_cast<__gm__ float*>(b) + static_cast<uint64_t>(pos) * plan.bCols, cnt * plan.bCols);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            float ab[kMaxK];
            const __ubuf__ float* aRow = aUb + i * plan.aCols;
            const __ubuf__ float* bRow = bUb + i * plan.bCols;
            for (uint32_t m1 = 0U; m1 < plan.d1; ++m1)
            {
                const float av = aRow[m1];
                for (uint32_t m2 = 0U; m2 < plan.d2; ++m2)
                {
                    ab[m1 * plan.d2 + m2] = av * bRow[m2];
                }
            }
            __ubuf__ float* oRow = outUb + i * plan.outWidth;
            for (uint32_t col = 0U; col < plan.outWidth; ++col)
            {
                float acc = 0.0F;
                const __ubuf__ float* wRow = wEffUb + col * kDim;
                for (uint32_t k = 0U; k < kDim; ++k)
                {
                    acc += wRow[k] * ab[k];
                }
                oRow[col] = acc;
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreF32(reinterpret_cast<__gm__ float*>(out) + static_cast<uint64_t>(pos) * plan.outWidth, outUb,
                 cnt * plan.outWidth);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ inline void AccumulateOnePath(const __ubuf__ float* aUb, const __ubuf__ float* bUb,
                                         const __ubuf__ float* wTmpUb, __ubuf__ float* outUb, uint32_t cnt,
                                         uint32_t mOut, uint32_t oa, uint32_t ob, uint32_t oo, const KernelTiling& plan)
{
    const uint32_t kDim = plan.d1 * plan.d2;
    for (uint32_t i = 0U; i < cnt; ++i)
    {
        const __ubuf__ float* aRow = aUb + i * plan.aCols + oa;
        const __ubuf__ float* bRow = bUb + i * plan.bCols + ob;
        __ubuf__ float* oRow = outUb + i * plan.outWidth + oo;
        for (uint32_t mo = 0U; mo < mOut; ++mo)
        {
            float acc = 0.0F;
            const __ubuf__ float* wRow = wTmpUb + mo * kDim;
            for (uint32_t m1 = 0U; m1 < plan.d1; ++m1)
            {
                const float av = aRow[m1];
                for (uint32_t m2 = 0U; m2 < plan.d2; ++m2)
                {
                    acc += wRow[m1 * plan.d2 + m2] * av * bRow[m2];
                }
            }
            oRow[mo] += acc;
        }
    }
}

__aicore__ inline void RunGeneralOffsetRows(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out,
                                            const __ubuf__ int32_t* pathUb, __ubuf__ float* wTmpUb, uint32_t r0,
                                            uint32_t r1, const KernelTiling& plan)
{
    __ubuf__ float* aUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ float* bUb = reinterpret_cast<__ubuf__ float*>(32768U);
    __ubuf__ float* outUb = reinterpret_cast<__ubuf__ float*>(65536U);
    const uint32_t pStride = plan.wLoDim * plan.d1 * plan.d2;

    for (uint32_t pos = r0; pos < r1; pos += kChunkRows)
    {
        const uint32_t cnt = MinU32(kChunkRows, r1 - pos);
        LoadF32(aUb, reinterpret_cast<__gm__ float*>(a) + static_cast<uint64_t>(pos) * plan.aCols, cnt * plan.aCols);
        LoadF32(bUb, reinterpret_cast<__gm__ float*>(b) + static_cast<uint64_t>(pos) * plan.bCols, cnt * plan.bCols);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        for (uint32_t i = 0U; i < cnt * plan.outWidth; ++i)
        {
            outUb[i] = 0.0F;
        }
        for (uint32_t p = 0U; p < plan.numPaths; ++p)
        {
            const uint32_t mOut = 2U * static_cast<uint32_t>(pathUb[p * 4U + 0U]) + 1U;
            const uint32_t oa = static_cast<uint32_t>(pathUb[p * 4U + 1U]);
            const uint32_t ob = static_cast<uint32_t>(pathUb[p * 4U + 2U]);
            const uint32_t oo = static_cast<uint32_t>(pathUb[p * 4U + 3U]);
            LoadF32(wTmpUb, reinterpret_cast<__gm__ float*>(w) + static_cast<uint64_t>(p) * pStride,
                    mOut * plan.d1 * plan.d2);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            AccumulateOnePath(aUb, bUb, wTmpUb, outUb, cnt, mOut, oa, ob, oo, plan);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreF32(reinterpret_cast<__gm__ float*>(out) + static_cast<uint64_t>(pos) * plan.outWidth, outUb,
                 cnt * plan.outWidth);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ inline void RunCgTensorProduct(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
                                          const KernelTiling& plan)
{
    if (plan.numPaths == 0U || plan.outWidth == 0U)
    {
        return;
    }
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t totalGroups = (plan.rows + 7U) >> 3;
    const uint32_t g0 = (cores > 0U) ? ((totalGroups * core) / cores) : 0U;
    const uint32_t g1 = (cores > 0U) ? ((totalGroups * (core + 1U)) / cores) : 0U;
    const uint32_t r0 = MinU32(g0 << 3, plan.rows);
    const uint32_t r1 = MinU32(g1 << 3, plan.rows);
    if (r0 >= r1)
    {
        return;
    }
    __ubuf__ int32_t* pathUb = reinterpret_cast<__ubuf__ int32_t*>(81920U);
    __ubuf__ float* wTmpUb = reinterpret_cast<__ubuf__ float*>(86016U);
    __ubuf__ float* wEffUb = reinterpret_cast<__ubuf__ float*>(90112U);
    LoadI32(pathUb, reinterpret_cast<__gm__ int32_t*>(path), plan.numPaths * 4U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    bool allZeroOffsets = true;
    for (uint32_t p = 0U; p < plan.numPaths; ++p)
    {
        if (pathUb[p * 4U + 1U] != 0 || pathUb[p * 4U + 2U] != 0)
        {
            allZeroOffsets = false;
            break;
        }
    }
    if (allZeroOffsets)
    {
        FoldWeightsZeroOffset(w, pathUb, wTmpUb, wEffUb, plan);
        RunFoldedRows(a, b, out, wEffUb, r0, r1, plan);
        return;
    }
    RunGeneralOffsetRows(a, b, w, out, pathUb, wTmpUb, r0, r1, plan);
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteCgTensorProduct(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
                                              const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    RunCgTensorProduct(a, b, w, path, out, plan);
#else
    (void)a;
    (void)b;
    (void)w;
    (void)path;
    (void)out;
    (void)plan;
#endif
}

}  // namespace cg_impl

#ifndef CG_TENSOR_PRODUCT_OPP

extern "C" __global__ __aicore__ void cg_tensor_product_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path,
                                                               GM_ADDR out, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const cg_impl::KernelTiling plan =
        cg_impl::LoadKernelTiling(reinterpret_cast<const __gm__ cg_impl::KernelTiling*>(tiling));
    cg_impl::ExecuteCgTensorProduct(a, b, w, path, out, plan);
}

extern "C" void cg_tensor_product_kernel_do(uint32_t blockDim, void* stream, const uint8_t* a, const uint8_t* b,
                                            const uint8_t* w, const uint8_t* path, uint8_t* out,
                                            const uint8_t* tiling)
{
    cg_tensor_product_kernel<<<blockDim, nullptr, stream>>>(const_cast<uint8_t*>(a), const_cast<uint8_t*>(b),
                                                            const_cast<uint8_t*>(w), const_cast<uint8_t*>(path), out,
                                                            const_cast<uint8_t*>(tiling));
}

#endif  // CG_TENSOR_PRODUCT_OPP
