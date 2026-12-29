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

namespace qsc_impl
{

using namespace AscendC;

constexpr uint32_t kSignBit = 0x80000000U;
constexpr uint32_t kWideTileC = 64U;
constexpr uint32_t kWideTileR = 32U;
constexpr uint32_t kMaxUbKeys = 8192U;

enum PathId : uint32_t
{
    kGeneral = 0U,
    kWide64 = 1U,
};

struct KernelTiling
{
    uint32_t rows, cols, mode;
    int32_t qmin, qmax;
    uint32_t pctBits, pathKey, blockDim;
};

union F32Bits
{
    float f;
    uint32_t u;
};

__aicore__ inline uint32_t FloatToBits(float v)
{
    F32Bits b{};
    b.f = v;
    return b.u;
}

__aicore__ inline float BitsToFloat(uint32_t u)
{
    F32Bits b{};
    b.u = u;
    return b.f;
}

__aicore__ inline bool IsNanF32(float v)
{
    const uint32_t u = FloatToBits(v) & 0x7FFFFFFFU;
    return u > 0x7F800000U;
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline uint32_t FloatToSortableKey(float v)
{
    const uint32_t u = FloatToBits(v);
    return ((u & kSignBit) != 0U) ? ~u : (u ^ kSignBit);
}

__aicore__ inline float SortableKeyToFloat(uint32_t key)
{
    const uint32_t u = ((key & kSignBit) != 0U) ? (key ^ kSignBit) : ~key;
    return BitsToFloat(u);
}

__aicore__ inline int32_t RoundHalfToEvenF32(float v)
{
    if (v >= 2147483520.0F)
    {
        return 2147483520;
    }
    if (v <= -2147483520.0F)
    {
        return -2147483520;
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
    return tr;
}

__aicore__ inline int8_t QuantizeOneF32(float v, float sc, int32_t zp, int32_t qmin, int32_t qmax, bool hasValid)
{
    if (!hasValid || IsNanF32(v))
    {
        return 0;
    }
    const float qf = (sc > 0.0F) ? (v / sc) : 0.0F;
    int32_t r = RoundHalfToEvenF32(qf) + zp;
    if (r < qmin)
    {
        r = qmin;
    }
    else if (r > qmax)
    {
        r = qmax;
    }
    return static_cast<int8_t>(r);
}

__aicore__ inline void ComputeMode1Params(float lo, float hi, int32_t qmin, int32_t qmax, float* outScale,
                                          int32_t* outZp)
{
    const float span = static_cast<float>(qmax - qmin);
    float s = 1.0F;
    int32_t z = qmin;
    if (lo > 0.0F)
    {
        s = (span > 0.0F) ? (hi / span) : 1.0F;
        z = qmin;
    }
    else if (hi < 0.0F)
    {
        s = (span > 0.0F) ? ((-lo) / span) : 1.0F;
        z = qmax;
    }
    else
    {
        const float diff = hi - lo;
        s = (span > 0.0F) ? (diff / span) : 1.0F;
        z = (diff > 0.0F) ? RoundHalfToEvenF32(static_cast<float>(qmin) - (lo * span) / diff) : qmin;
    }
    if (s <= 0.0F)
    {
        s = 1.0F;
    }
    if (z < qmin)
    {
        z = qmin;
    }
    else if (z > qmax)
    {
        z = qmax;
    }
    *outScale = s;
    *outZp = z;
}

__aicore__ inline float ComputePow2Scale(float rad, float qmaxF)
{
    if (rad <= 0.0F || qmaxF <= 0.0F)
    {
        return 1.0F;
    }
    const float s0 = (qmaxF > 0.0F) ? (rad / qmaxF) : 1.0F;
    const uint32_t exp = (FloatToBits(s0) >> 23) & 0xFFU;
    const uint32_t startExp = (exp > 1U) ? (exp - 1U) : 1U;
    float s = BitsToFloat(startExp << 23);
    while (s * qmaxF < rad)
    {
        s *= 2.0F;
    }
    return s;
}

__aicore__ inline void ComputeSymParams(float rad, uint32_t mode, int32_t qmax, float* outScale, int32_t* outZp)
{
    const float qmaxF = static_cast<float>(qmax);
    float s = 1.0F;
    if (rad > 0.0F)
    {
        s = (mode == 3U) ? ComputePow2Scale(rad, qmaxF) : ((qmaxF > 0.0F) ? (rad / qmaxF) : 1.0F);
    }
    *outScale = s;
    *outZp = 0;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.rows = raw->rows;
    plan.cols = raw->cols;
    plan.mode = raw->mode;
    plan.pctBits = raw->pctBits;
    plan.qmin = raw->qmin;
    plan.qmax = raw->qmax;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadFloats(__ubuf__ float* dst, __gm__ float* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    if ((count & 7U) == 0U && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL))
    {
        copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>(count >> 3), 0, 0);
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

template <typename T>
__aicore__ inline void StoreB32(__gm__ T* dst, __ubuf__ T* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    if ((count & 7U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(count >> 3), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreFloats(__gm__ float* dst, __ubuf__ float* src, uint32_t count)
{
    StoreB32<float>(dst, src, count);
}

__aicore__ inline void StoreI32(__gm__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count)
{
    StoreB32<int32_t>(dst, src, count);
}

__aicore__ inline void StoreI8(__gm__ int8_t* dst, __ubuf__ int8_t* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    if ((count & 31U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(count >> 5), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b8(dst, src, 0, 1, count, 0, 0, 0, 0);
}

__aicore__ inline uint32_t CountLessUb(const __ubuf__ uint32_t* keys, uint32_t count, uint32_t probe)
{
    uint32_t lt = 0U;
    for (uint32_t i = 0U; i < count; ++i)
    {
        if (keys[i] < probe)
        {
            ++lt;
        }
    }
    return lt;
}

__aicore__ inline uint32_t CountLessGm(__gm__ float* gx, uint32_t rows, uint32_t cols, uint32_t c, uint32_t probe,
                                       __ubuf__ float* rowUb)
{
    uint32_t lt = 0U;
    for (uint32_t r = 0U; r < rows; ++r)
    {
        LoadFloats(rowUb, gx + static_cast<uint64_t>(r) * cols + c, 1U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const float v = rowUb[0];
        if (!IsNanF32(v) && FloatToSortableKey(v) < probe)
        {
            ++lt;
        }
    }
    return lt;
}

__aicore__ inline float RadixSelectUb(const __ubuf__ uint32_t* keys, uint32_t count, uint32_t targetIdx)
{
    uint32_t prefix = 0U;
    for (int32_t bit = 31; bit >= 0; --bit)
    {
        const uint32_t probe = prefix | (1U << static_cast<uint32_t>(bit));
        if (CountLessUb(keys, count, probe) <= targetIdx)
        {
            prefix = probe;
        }
    }
    return SortableKeyToFloat(prefix);
}

__aicore__ inline float RadixSelectGm(__gm__ float* gx, uint32_t rows, uint32_t cols, uint32_t c, uint32_t targetIdx,
                                      __ubuf__ float* rowUb)
{
    uint32_t prefix = 0U;
    for (int32_t bit = 31; bit >= 0; --bit)
    {
        const uint32_t probe = prefix | (1U << static_cast<uint32_t>(bit));
        if (CountLessGm(gx, rows, cols, c, probe, rowUb) <= targetIdx)
        {
            prefix = probe;
        }
    }
    return SortableKeyToFloat(prefix);
}

__aicore__ inline float EvalOrderStat(__gm__ float* gx, uint32_t rows, uint32_t cols, uint32_t c, uint32_t valid,
                                      bool keysInUb, __ubuf__ uint32_t* keyUb, __ubuf__ float* rowUb, float pct)
{
    const float vm1 = static_cast<float>(static_cast<int32_t>(valid - 1U));
    const float pos = (vm1 * pct) / 100.0F;
    const int32_t idxI = static_cast<int32_t>(pos);
    const uint32_t idx = (idxI > 0) ? static_cast<uint32_t>(idxI) : 0U;
    const float frac = pos - static_cast<float>(idxI);
    float val = keysInUb ? RadixSelectUb(keyUb, valid, idx) : RadixSelectGm(gx, rows, cols, c, idx, rowUb);
    if (frac > 0.0F && idx + 1U < valid)
    {
        const float nxt =
            keysInUb ? RadixSelectUb(keyUb, valid, idx + 1U) : RadixSelectGm(gx, rows, cols, c, idx + 1U, rowUb);
        val += (nxt - val) * frac;
    }
    return val;
}

__aicore__ inline float ComputePercentileRadius(__gm__ float* gx, uint32_t rows, uint32_t cols, uint32_t c,
                                                uint32_t valid, __ubuf__ uint32_t* keyUb, __ubuf__ float* rowUb,
                                                float pct)
{
    const bool keysInUb = (rows <= kMaxUbKeys);
    if (keysInUb)
    {
        uint32_t kPos = 0U;
        for (uint32_t r = 0U; r < rows; ++r)
        {
            LoadFloats(rowUb, gx + static_cast<uint64_t>(r) * cols + c, 1U);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            const float v = rowUb[0];
            if (!IsNanF32(v))
            {
                keyUb[kPos] = FloatToSortableKey(v);
                ++kPos;
            }
        }
    }
    const float pLo = EvalOrderStat(gx, rows, cols, c, valid, keysInUb, keyUb, rowUb, 100.0F - pct);
    const float pHi = EvalOrderStat(gx, rows, cols, c, valid, keysInUb, keyUb, rowUb, pct);
    const float aLo = (pLo < 0.0F) ? -pLo : pLo;
    const float aHi = (pHi < 0.0F) ? -pHi : pHi;
    return (aLo > aHi) ? aLo : aHi;
}

__aicore__ inline void AccumWide64Row(const __ubuf__ float* rowPtr, float lo[kWideTileC], float hi[kWideTileC],
                                      uint32_t valid[kWideTileC])
{
    for (uint32_t cc = 0U; cc < kWideTileC; ++cc)
    {
        const float v = rowPtr[cc];
        if (!IsNanF32(v))
        {
            lo[cc] = (v < lo[cc]) ? v : lo[cc];
            hi[cc] = (v > hi[cc]) ? v : hi[cc];
            valid[cc] = 1U;
        }
    }
}

__aicore__ inline void ReduceWide64Tile(__gm__ float* gx, uint32_t rows, uint32_t cols, uint32_t col,
                                        __ubuf__ float* xUb, float lo[kWideTileC], float hi[kWideTileC],
                                        uint32_t valid[kWideTileC])
{
    for (uint32_t cc = 0U; cc < kWideTileC; ++cc)
    {
        lo[cc] = 1e38F;
        hi[cc] = -1e38F;
        valid[cc] = 0U;
    }
    for (uint32_t r0 = 0U; r0 < rows; r0 += kWideTileR)
    {
        const uint32_t rCnt = MinU32(kWideTileR, rows - r0);
        for (uint32_t rr = 0U; rr < rCnt; ++rr)
        {
            LoadFloats(xUb + rr * kWideTileC, gx + static_cast<uint64_t>(r0 + rr) * cols + col, kWideTileC);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t rr = 0U; rr < rCnt; ++rr)
        {
            AccumWide64Row(xUb + rr * kWideTileC, lo, hi, valid);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void EncodeWide64Tile(__gm__ float* gx, __gm__ int8_t* gq, uint32_t col, __ubuf__ float* xUb,
                                        __ubuf__ int8_t* qUb, const __ubuf__ float* scUb, const __ubuf__ int32_t* zpUb,
                                        const uint32_t valid[kWideTileC], const KernelTiling& plan)
{
    for (uint32_t r0 = 0U; r0 < plan.rows; r0 += kWideTileR)
    {
        const uint32_t rCnt = MinU32(kWideTileR, plan.rows - r0);
        for (uint32_t rr = 0U; rr < rCnt; ++rr)
        {
            LoadFloats(xUb + rr * kWideTileC, gx + static_cast<uint64_t>(r0 + rr) * plan.cols + col, kWideTileC);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t rr = 0U; rr < rCnt; ++rr)
        {
            const uint32_t base = rr * kWideTileC;
            for (uint32_t cc = 0U; cc < kWideTileC; ++cc)
            {
                qUb[base + cc] = QuantizeOneF32(xUb[base + cc], scUb[cc], zpUb[cc], plan.qmin, plan.qmax,
                                                valid[cc] != 0U);
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        for (uint32_t rr = 0U; rr < rCnt; ++rr)
        {
            StoreI8(gq + static_cast<uint64_t>(r0 + rr) * plan.cols + col, qUb + rr * kWideTileC, kWideTileC);
        }
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void FinalizeWide64Tile(const float lo[kWideTileC], const float hi[kWideTileC],
                                          const uint32_t valid[kWideTileC], __ubuf__ float* scUb,
                                          __ubuf__ int32_t* zpUb, const KernelTiling& plan)
{
    for (uint32_t cc = 0U; cc < kWideTileC; ++cc)
    {
        float sc = 1.0F;
        int32_t zv = 0;
        if (valid[cc] != 0U)
        {
            if (plan.mode == 1U)
            {
                ComputeMode1Params(lo[cc], hi[cc], plan.qmin, plan.qmax, &sc, &zv);
            }
            else
            {
                const float aLo = (lo[cc] < 0.0F) ? -lo[cc] : lo[cc];
                const float aHi = (hi[cc] < 0.0F) ? -hi[cc] : hi[cc];
                ComputeSymParams((aLo > aHi) ? aLo : aHi, plan.mode, plan.qmax, &sc, &zv);
            }
        }
        scUb[cc] = sc;
        zpUb[cc] = zv;
    }
}

__aicore__ inline void RunWide64(GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    const uint32_t totalTiles = plan.cols >> 6;
    const uint32_t t0 = (cores > 0U) ? ((totalTiles * core) / cores) : 0U;
    const uint32_t t1 = (cores > 0U) ? ((totalTiles * (core + 1U)) / cores) : 0U;
    __gm__ float* gx = reinterpret_cast<__gm__ float*>(x);
    __gm__ int8_t* gq = reinterpret_cast<__gm__ int8_t*>(q);
    __ubuf__ float* xUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ int8_t* qUb = reinterpret_cast<__ubuf__ int8_t*>(16384U);
    __ubuf__ float* scUb = reinterpret_cast<__ubuf__ float*>(20480U);
    __ubuf__ int32_t* zpUb = reinterpret_cast<__ubuf__ int32_t*>(20736U);

    for (uint32_t t = t0; t < t1; ++t)
    {
        const uint32_t col = t << 6;
        float lo[kWideTileC];
        float hi[kWideTileC];
        uint32_t valid[kWideTileC];
        ReduceWide64Tile(gx, plan.rows, plan.cols, col, xUb, lo, hi, valid);
        FinalizeWide64Tile(lo, hi, valid, scUb, zpUb, plan);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreFloats(reinterpret_cast<__gm__ float*>(scale) + col, scUb, kWideTileC);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(zp) + col, zpUb, kWideTileC);
        pipe_barrier(PIPE_ALL);
        EncodeWide64Tile(gx, gq, col, xUb, qUb, scUb, zpUb, valid, plan);
    }
}

__aicore__ inline void ReduceGeneralChunk(__gm__ float* gx, uint32_t rows, uint32_t cols, uint32_t c0, uint32_t cCnt,
                                          __ubuf__ float* rowUb, __ubuf__ float* loUb, __ubuf__ float* hiUb,
                                          __ubuf__ uint32_t* cntUb)
{
    for (uint32_t c = 0U; c < cCnt; ++c)
    {
        loUb[c] = 1e38F;
        hiUb[c] = -1e38F;
        cntUb[c] = 0U;
    }
    for (uint32_t r = 0U; r < rows; ++r)
    {
        LoadFloats(rowUb, gx + static_cast<uint64_t>(r) * cols + c0, cCnt);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t c = 0U; c < cCnt; ++c)
        {
            const float v = rowUb[c];
            if (!IsNanF32(v))
            {
                if (v < loUb[c])
                {
                    loUb[c] = v;
                }
                if (v > hiUb[c])
                {
                    hiUb[c] = v;
                }
                cntUb[c] += 1U;
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void EncodeGeneralChunk(__gm__ float* gx, __gm__ int8_t* gq, uint32_t c0, uint32_t cCnt,
                                          __ubuf__ float* rowUb, __ubuf__ int8_t* qRowUb, const __ubuf__ float* scUb,
                                          const __ubuf__ int32_t* zpUb, const __ubuf__ uint32_t* cntUb,
                                          const KernelTiling& plan)
{
    for (uint32_t r = 0U; r < plan.rows; ++r)
    {
        LoadFloats(rowUb, gx + static_cast<uint64_t>(r) * plan.cols + c0, cCnt);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t c = 0U; c < cCnt; ++c)
        {
            qRowUb[c] = QuantizeOneF32(rowUb[c], scUb[c], zpUb[c], plan.qmin, plan.qmax, cntUb[c] > 0U);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreI8(gq + static_cast<uint64_t>(r) * plan.cols + c0, qRowUb, cCnt);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void FinalizeGeneralChunk(__gm__ float* gx, uint32_t c0, uint32_t cCnt, float pct,
                                            __ubuf__ float* rowUb, const __ubuf__ float* loUb,
                                            const __ubuf__ float* hiUb, const __ubuf__ uint32_t* cntUb,
                                            __ubuf__ float* scUb, __ubuf__ int32_t* zpUb, __ubuf__ uint32_t* keyUb,
                                            const KernelTiling& plan)
{
    for (uint32_t c = 0U; c < cCnt; ++c)
    {
        float sc = 1.0F;
        int32_t zv = 0;
        if (cntUb[c] > 0U)
        {
            if (plan.mode == 1U)
            {
                ComputeMode1Params(loUb[c], hiUb[c], plan.qmin, plan.qmax, &sc, &zv);
            }
            else if (plan.mode == 2U)
            {
                const float rad =
                    ComputePercentileRadius(gx, plan.rows, plan.cols, c0 + c, cntUb[c], keyUb, rowUb, pct);
                ComputeSymParams(rad, plan.mode, plan.qmax, &sc, &zv);
            }
            else
            {
                const float aLo = (loUb[c] < 0.0F) ? -loUb[c] : loUb[c];
                const float aHi = (hiUb[c] < 0.0F) ? -hiUb[c] : hiUb[c];
                ComputeSymParams((aLo > aHi) ? aLo : aHi, plan.mode, plan.qmax, &sc, &zv);
            }
        }
        scUb[c] = sc;
        zpUb[c] = zv;
    }
}

__aicore__ inline void RunGeneral(GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, const KernelTiling& plan)
{
    __gm__ float* gx = reinterpret_cast<__gm__ float*>(x);
    __gm__ int8_t* gq = reinterpret_cast<__gm__ int8_t*>(q);
    __ubuf__ float* rowUb = reinterpret_cast<__ubuf__ float*>(0U);
    __ubuf__ int8_t* qRowUb = reinterpret_cast<__ubuf__ int8_t*>(4096U);
    __ubuf__ float* loUb = reinterpret_cast<__ubuf__ float*>(8192U);
    __ubuf__ float* hiUb = reinterpret_cast<__ubuf__ float*>(12288U);
    __ubuf__ uint32_t* cntUb = reinterpret_cast<__ubuf__ uint32_t*>(16384U);
    __ubuf__ float* scUb = reinterpret_cast<__ubuf__ float*>(20480U);
    __ubuf__ int32_t* zpUb = reinterpret_cast<__ubuf__ int32_t*>(24576U);
    __ubuf__ uint32_t* keyUb = reinterpret_cast<__ubuf__ uint32_t*>(32768U);
    const float pct = BitsToFloat(plan.pctBits);

    for (uint32_t c0 = 0U; c0 < plan.cols; c0 += 1024U)
    {
        const uint32_t cCnt = MinU32(1024U, plan.cols - c0);
        ReduceGeneralChunk(gx, plan.rows, plan.cols, c0, cCnt, rowUb, loUb, hiUb, cntUb);
        FinalizeGeneralChunk(gx, c0, cCnt, pct, rowUb, loUb, hiUb, cntUb, scUb, zpUb, keyUb, plan);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        StoreFloats(reinterpret_cast<__gm__ float*>(scale) + c0, scUb, cCnt);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(zp) + c0, zpUb, cCnt);
        pipe_barrier(PIPE_ALL);
        EncodeGeneralChunk(gx, gq, c0, cCnt, rowUb, qRowUb, scUb, zpUb, cntUb, plan);
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteQuantScaleCalib(GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    if (plan.pathKey == kWide64)
    {
        RunWide64(x, scale, zp, q, plan);
        return;
    }
    RunGeneral(x, scale, zp, q, plan);
#else
    (void)x;
    (void)scale;
    (void)zp;
    (void)q;
    (void)plan;
#endif
}

}  // namespace qsc_impl

#ifndef QUANT_SCALE_CALIB_OPP

extern "C" __global__ __aicore__ void quant_scale_calib_kernel(GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
                                                               GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const qsc_impl::KernelTiling plan =
        qsc_impl::LoadKernelTiling(reinterpret_cast<const __gm__ qsc_impl::KernelTiling*>(tiling));
    qsc_impl::ExecuteQuantScaleCalib(x, scale, zp, q, plan);
}

extern "C" void quant_scale_calib_kernel_do(uint32_t blockDim, void* stream, const uint8_t* x, uint8_t* scale,
                                            uint8_t* zp, uint8_t* q, const uint8_t* tiling)
{
    quant_scale_calib_kernel<<<blockDim, nullptr, stream>>>(const_cast<uint8_t*>(x), scale, zp, q,
                                                            const_cast<uint8_t*>(tiling));
}

#endif  // QUANT_SCALE_CALIB_OPP
