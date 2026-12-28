/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_TILING_H_
#define BUCKET_PACK_MASK_TILING_H_

#include <cstdint>

struct BucketPackMaskTiling
{
    uint32_t kind;
    uint32_t pad32;
    int32_t esz;
    uint32_t limU32;
    uint64_t a0;
    uint64_t a1;
    int64_t batch;
    int64_t ncols;
    int64_t ng;
    int64_t cap;
    int64_t workers;
    int64_t edNum;
    int64_t edLim[64];
};

namespace bucket_pack_host_plan
{
constexpr uint32_t kIdentSmall = 1U;
constexpr uint32_t kIdentCyc = 2U;
constexpr uint32_t kOneDropU32 = 3U;
constexpr uint32_t kTwoBktU32 = 4U;
constexpr uint32_t kTwoBktF16 = 5U;
constexpr uint32_t kMultiBktU32 = 6U;
constexpr uint32_t kFallback = 7U;

inline uint32_t FloatToBits(float x)
{
    union
    {
        float f;
        uint32_t u;
    } conv{};
    conv.f = x;
    return conv.u;
}

inline uint16_t CvtF32ToF16(float x)
{
    const uint32_t bits = FloatToBits(x);
    const uint32_t sgn = (bits >> 16) & 0x8000U;
    const uint32_t exp = (bits >> 23) & 0xFFU;
    const uint32_t man = bits & 0x7FFFFFU;
    if (exp == 0xFFU)
    {
        return static_cast<uint16_t>(sgn | 0x7C00U | (man ? ((man >> 13) | 1U) : 0U));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 112;
    if (unbiased >= 31)
    {
        return static_cast<uint16_t>(sgn | 0x7C00U);
    }
    if (unbiased <= 0)
    {
        if (unbiased < -10)
        {
            return static_cast<uint16_t>(sgn);
        }
        const uint32_t sig = (man | 0x800000U) >> (1 - unbiased);
        const uint32_t rnd = (sig + 0x1000U + ((sig >> 13) & 1U)) >> 13;
        return static_cast<uint16_t>(sgn | rnd);
    }
    const uint32_t base = (static_cast<uint32_t>(unbiased) << 10) | (man >> 13);
    const uint32_t tail = man & 0x1FFFU;
    const uint32_t inc = (tail > 0x1000U || (tail == 0x1000U && (base & 1U))) ? 1U : 0U;
    return static_cast<uint16_t>(sgn | (base + inc));
}

inline uint16_t ClampEdgeU16(int64_t val, int64_t upper)
{
    if (val <= 0)
    {
        return 0U;
    }
    return (val > upper) ? static_cast<uint16_t>(upper) : static_cast<uint16_t>(val);
}

inline uint64_t EncodeMeta(uint32_t cap, uint32_t flags, uint32_t cols, uint32_t rows, uint32_t bsz)
{
    return (static_cast<uint64_t>(cap & 0xFFFFU)) |
           (static_cast<uint64_t>(flags & 0xFFU) << 16) |
           (static_cast<uint64_t>(cols & 0xFFFFU) << 24) |
           (static_cast<uint64_t>(rows & 0xFFFFU) << 40) |
           (static_cast<uint64_t>(bsz & 0xFFU) << 56);
}

inline uint32_t ComputePad32(bool isF16, float padValue)
{
    if (isF16)
    {
        const uint16_t h = CvtF32ToF16(padValue);
        return (static_cast<uint32_t>(h) << 16) | static_cast<uint32_t>(h);
    }
    return FloatToBits(padValue);
}

inline bool ValidatePlanArgs(int64_t nrows, int64_t ncols, int64_t batch, int64_t ng, int64_t cap,
                             int64_t esz, const int64_t* boundaries, int64_t bLen, int64_t availVecCores)
{
    const bool dimsOk = (nrows > 0) && (ncols > 0) && (batch > 0);
    const bool groupOk = (ng > 0) && (cap > 0) && (availVecCores > 0);
    const bool edgesOk = (boundaries != nullptr) && (bLen > 0) && (bLen <= 64);
    if (!dimsOk || !groupOk || !edgesOk)
    {
        return false;
    }
    int64_t rowBytes = 0;
    int64_t totalInBytes = 0;
    int64_t totalSlots = 0;
    int64_t totalOutBytes = 0;
    const bool mulOverflow = __builtin_mul_overflow(ncols, esz, &rowBytes) ||
                             __builtin_mul_overflow(nrows, rowBytes, &totalInBytes) ||
                             __builtin_mul_overflow(ng, cap, &totalSlots) ||
                             __builtin_mul_overflow(totalSlots, rowBytes, &totalOutBytes);
    return !mulOverflow;
}

inline bool TryPlanIdent(int64_t nrows, int64_t ncols, int64_t batch, int64_t cap,
                         int64_t esz, int64_t availVecCores, BucketPackMaskTiling& t, uint32_t& blockDim)
{
    const int64_t payBytes = nrows * ncols * esz;
    const bool smallOk = (payBytes <= 16384) && (batch <= 63) && (nrows <= 64) && ((payBytes & 3) == 0);
    if (smallOk)
    {
        const uint32_t d32 = ((payBytes & 31) == 0) ? 1U : 0U;
        const uint32_t m4 = ((nrows & 3) == 0) ? 2U : 0U;
        const uint32_t r32 = ((payBytes & 31) == 0) ? 4U : 0U;
        t.kind = kIdentSmall;
        t.a0 = static_cast<uint64_t>(static_cast<uint32_t>(payBytes)) |
               (static_cast<uint64_t>(static_cast<uint32_t>(nrows)) << 32) |
               (static_cast<uint64_t>(d32 | m4 | r32) << 48) |
               (static_cast<uint64_t>(static_cast<uint32_t>(batch)) << 56);
        blockDim = 1U;
        return true;
    }
    const int64_t sdMix = (availVecCores >= 16) ? (availVecCores >> 2) : ((availVecCores + 1) >> 1);
    const int64_t gridMix = (payBytes <= (24LL << 20)) ? sdMix : (availVecCores >> 1);
    const int64_t gridAiv = gridMix * 2;
    const bool cycSizeOk = (gridMix >= 1) && (payBytes >= gridAiv * 31232LL) && ((payBytes & 31) == 0);
    const bool cycDimsOk = (batch <= 4000) && (cap <= 0xFFFFFFLL);
    if (cycSizeOk && cycDimsOk)
    {
        t.kind = kIdentCyc;
        t.a0 = static_cast<uint64_t>(batch) | (static_cast<uint64_t>(cap) << 16);
        t.a1 = static_cast<uint64_t>(payBytes);
        blockDim = static_cast<uint32_t>(gridMix);
        return true;
    }
    return false;
}

inline bool TryPlanOneDrop(bool rowIsU32, int64_t nrows, int64_t cols32, int64_t batch, int64_t ng,
                           int64_t cap, const int64_t* boundaries, int64_t bLen,
                           BucketPackMaskTiling& t, uint32_t& blockDim)
{
    const bool shapeOk = rowIsU32 && (ng == 1) && (batch <= 63) && (cap <= 64);
    const bool boundsOk = (nrows <= 65535) && (cols32 <= 65535);
    if (!shapeOk || !boundsOk)
    {
        return false;
    }
    const int64_t inB = nrows * cols32 * 4;
    const int64_t outB = cap * cols32 * 4;
    if (inB > 16384 || outB > 256)
    {
        return false;
    }
    const uint32_t fS = ((inB & 31) == 0) ? 1U : 0U;
    const uint32_t fD = ((outB & 31) == 0) ? 2U : 0U;
    const uint32_t fM = ((cap & 3) == 0) ? 4U : 0U;
    t.kind = kOneDropU32;
    t.a0 = EncodeMeta(static_cast<uint32_t>(cap), fS | fD | fM, static_cast<uint32_t>(cols32),
                      static_cast<uint32_t>(nrows), static_cast<uint32_t>(batch));
    t.limU32 = ClampEdgeU16(boundaries[bLen - 1], nrows);
    blockDim = 1U;
    return true;
}

inline bool TryPlanTwoBkt(bool isF16, bool rowIsU32, int64_t nrows, int64_t ncols, int64_t cols32,
                          int64_t batch, int64_t ng, int64_t cap, int64_t esz, const int64_t* boundaries,
                          int64_t bLen, uint32_t pad32, BucketPackMaskTiling& t, uint32_t& blockDim)
{
    const bool shapeOk = (ng == 2) && (bLen == 2) && (batch <= 63) && (cap <= 16);
    const bool dimsOk = (nrows <= 65535) && (ncols <= 65535);
    if (!shapeOk || !dimsOk)
    {
        return false;
    }
    const int64_t inB = nrows * ncols * esz;
    const int64_t outB = 2 * cap * ncols * esz;
    if (inB > 16384 || outB > 256)
    {
        return false;
    }
    const uint32_t fS = ((inB & 31) == 0) ? 1U : 0U;
    const uint32_t fD = ((outB & 31) == 0) ? 2U : 0U;
    const uint32_t fM = (((2 * cap) & 3) == 0) ? 4U : 0U;
    const uint64_t bndPad = static_cast<uint64_t>(ClampEdgeU16(boundaries[0], nrows)) |
                            (static_cast<uint64_t>(ClampEdgeU16(boundaries[1], nrows)) << 16) |
                            (static_cast<uint64_t>(pad32) << 32);
    if (rowIsU32)
    {
        t.kind = kTwoBktU32;
        t.a0 = EncodeMeta(static_cast<uint32_t>(cap), fS | fD | fM, static_cast<uint32_t>(cols32),
                          static_cast<uint32_t>(nrows), static_cast<uint32_t>(batch));
        t.a1 = bndPad;
        blockDim = 1U;
        return true;
    }
    if (isF16 && fS != 0U && ((outB & 3) == 0))
    {
        t.kind = kTwoBktF16;
        t.a0 = EncodeMeta(static_cast<uint32_t>(cap), fS | fD | fM, static_cast<uint32_t>(ncols),
                          static_cast<uint32_t>(nrows), static_cast<uint32_t>(batch));
        t.a1 = bndPad;
        blockDim = 1U;
        return true;
    }
    return false;
}

inline bool TryPlanMultiBkt(bool rowIsU32, int64_t nrows, int64_t cols32, int64_t batch, int64_t ng,
                            int64_t cap, const int64_t* boundaries, int64_t bLen, uint32_t pad32,
                            BucketPackMaskTiling& t, uint32_t& blockDim)
{
    const bool groupOk = rowIsU32 && (ng == bLen) && (bLen >= 1) && (bLen <= 4);
    const bool dimsOk = (batch <= 63) && (nrows <= 255) && (cols32 <= 255);
    const bool capOk = (cap <= 63) && (ng * cap <= 64);
    if (!groupOk || !dimsOk || !capOk)
    {
        return false;
    }
    const int64_t inB = nrows * cols32 * 4;
    const int64_t outB = ng * cap * cols32 * 4;
    if (inB > 16384 || outB > 32768)
    {
        return false;
    }
    t.kind = kMultiBktU32;
    t.a0 = static_cast<uint64_t>(batch) | (static_cast<uint64_t>(cap) << 6) |
           (static_cast<uint64_t>(ng - 1) << 12) | (static_cast<uint64_t>(nrows) << 16) |
           (static_cast<uint64_t>(cols32) << 24) | (static_cast<uint64_t>(pad32) << 32);
    uint64_t edgesW = 0ULL;
    for (int64_t k = 0; k < 4; ++k)
    {
        const uint64_t e = (k < bLen) ? static_cast<uint64_t>(ClampEdgeU16(boundaries[k], nrows)) : 0ULL;
        edgesW |= (e << (k * 16));
    }
    t.a1 = edgesW;
    blockDim = 1U;
    return true;
}

inline void PlanFallback(int64_t ncols, int64_t ng, int64_t cap, int64_t esz,
                         int64_t availVecCores, BucketPackMaskTiling& t, uint32_t& blockDim)
{
    const int64_t sdAiv = (availVecCores >= 16) ? (availVecCores >> 1) : availVecCores;
    int64_t workers = 1;
    const int64_t grpBytes = cap * ncols * esz;
    if (ng > 1 && ((cap & 63) == 0) && ((grpBytes & 63) == 0))
    {
        workers = (ng < sdAiv) ? ng : sdAiv;
    }
    t.kind = kFallback;
    t.workers = workers;
    blockDim = static_cast<uint32_t>((workers + 1) >> 1);
}

inline bool BuildPlan(int64_t nrows, int64_t ncols, int64_t batch, int64_t ng, int64_t cap,
                      bool isF16, const int64_t* boundaries, int64_t bLen, float padValue,
                      int64_t availVecCores, BucketPackMaskTiling& t, uint32_t& blockDim)
{
    const int64_t esz = isF16 ? 2LL : 4LL;
    if (!ValidatePlanArgs(nrows, ncols, batch, ng, cap, esz, boundaries, bLen, availVecCores))
    {
        return false;
    }
    const uint32_t pad32 = ComputePad32(isF16, padValue);
    t = BucketPackMaskTiling{};
    t.pad32 = pad32;
    t.esz = static_cast<int32_t>(esz);
    t.batch = batch;
    t.ncols = ncols;
    t.ng = ng;
    t.cap = cap;
    t.edNum = bLen;
    for (int64_t k = 0; k < bLen; ++k)
    {
        t.edLim[k] = boundaries[k];
    }

    if (ng == 1 && cap == nrows && TryPlanIdent(nrows, ncols, batch, cap, esz, availVecCores, t, blockDim))
    {
        return true;
    }
    const bool rowIsU32 = (!isF16) || ((ncols & 1) == 0);
    const int64_t cols32 = isF16 ? (ncols >> 1) : ncols;
    if (TryPlanOneDrop(rowIsU32, nrows, cols32, batch, ng, cap, boundaries, bLen, t, blockDim))
    {
        return true;
    }
    if (TryPlanTwoBkt(isF16, rowIsU32, nrows, ncols, cols32, batch, ng, cap, esz,
                      boundaries, bLen, pad32, t, blockDim))
    {
        return true;
    }
    if (TryPlanMultiBkt(rowIsU32, nrows, cols32, batch, ng, cap, boundaries, bLen, pad32, t, blockDim))
    {
        return true;
    }
    PlanFallback(ncols, ng, cap, esz, availVecCores, t, blockDim);
    return true;
}

}  // namespace bucket_pack_host_plan

#endif  // BUCKET_PACK_MASK_TILING_H_
