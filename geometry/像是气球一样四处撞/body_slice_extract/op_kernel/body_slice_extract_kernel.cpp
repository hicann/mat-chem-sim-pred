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
#include <type_traits>

#include "kernel_operator.h"

namespace bse_impl
{

constexpr uint32_t kPathGeneral = 0U;
constexpr uint32_t kPathFullVolume = 1U;
constexpr uint32_t kPathFullTail = 2U;
constexpr uint32_t kPathFullTailRing = 3U;
constexpr uint32_t kPathWideAlignedCrop = 4U;
constexpr uint32_t kPathBatchStripVreduce = 5U;
constexpr uint32_t kPathSmallAlignedPad = 6U;

struct KernelTiling
{
    uint32_t batches;
    uint32_t d1;
    uint32_t d2;
    uint32_t d3;
    uint32_t s1;
    uint32_t s2;
    uint32_t s3;
    uint32_t cropFlag;
    uint32_t fillBits32;
    uint32_t dtypeFlag;
    uint32_t pathKey;
    uint32_t blockDim;
    uint32_t param0;
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
};

struct Shape3D
{
    int32_t d1;
    int32_t d2;
    int32_t d3;
    int32_t s1;
    int32_t s2;
    int32_t s3;
};

struct AxisPlan
{
    int32_t begin;
    int32_t end;
    int32_t source;
    int32_t step;
};

struct BatchMeta
{
    int32_t a;
    int32_t b;
    int32_t c;
    int32_t t0;
    int32_t t1;
    int32_t t2;
};

static __aicore__ inline Shape3D MakeShape(const KernelTiling& tiling)
{
    return Shape3D{
        static_cast<int32_t>(tiling.d1), static_cast<int32_t>(tiling.d2), static_cast<int32_t>(tiling.d3),
        static_cast<int32_t>(tiling.s1), static_cast<int32_t>(tiling.s2), static_cast<int32_t>(tiling.s3),
    };
}

static __aicore__ inline AxisPlan PlanAxisCropPos(int64_t first, int32_t step, int32_t dim, int32_t length)
{
    if (first < 0)
    {
        const int64_t skips = (-first + static_cast<int64_t>(step) - 1) / static_cast<int64_t>(step);
        first += skips * static_cast<int64_t>(step);
    }
    if (first >= dim)
    {
        return AxisPlan{0, 0, 0, step};
    }
    const int64_t valid = (static_cast<int64_t>(dim) - 1 - first) / static_cast<int64_t>(step) + 1;
    const int64_t count = (static_cast<int64_t>(length) < valid) ? static_cast<int64_t>(length) : valid;
    return AxisPlan{0, static_cast<int32_t>(count), static_cast<int32_t>(first), step};
}

static __aicore__ inline AxisPlan PlanAxisCropNeg(int64_t first, int32_t step, int32_t dim, int32_t length)
{
    const int64_t stride = -static_cast<int64_t>(step);
    if (first >= dim)
    {
        const int64_t skips = (first - static_cast<int64_t>(dim)) / stride + 1;
        first -= skips * stride;
    }
    if (first < 0)
    {
        return AxisPlan{0, 0, 0, step};
    }
    const int64_t valid = first / stride + 1;
    const int64_t count = (static_cast<int64_t>(length) < valid) ? static_cast<int64_t>(length) : valid;
    return AxisPlan{0, static_cast<int32_t>(count), static_cast<int32_t>(first), step};
}

static __aicore__ inline AxisPlan PlanAxisPadPos(int64_t first, int32_t step, int32_t dim, int32_t length)
{
    int64_t begin = 0;
    if (first < 0)
    {
        begin = (-first + static_cast<int64_t>(step) - 1) / static_cast<int64_t>(step);
        if (begin >= length)
        {
            return AxisPlan{0, 0, 0, step};
        }
    }
    const int64_t src = first + begin * static_cast<int64_t>(step);
    if (src >= dim)
    {
        return AxisPlan{0, 0, 0, step};
    }
    const int64_t valid = (static_cast<int64_t>(dim) - 1 - src) / static_cast<int64_t>(step) + 1;
    const int64_t rem = static_cast<int64_t>(length) - begin;
    const int64_t count = (rem < valid) ? rem : valid;
    return AxisPlan{static_cast<int32_t>(begin), static_cast<int32_t>(begin + count), static_cast<int32_t>(src), step};
}

static __aicore__ inline AxisPlan PlanAxisPadNeg(int64_t first, int32_t step, int32_t dim, int32_t length)
{
    const int64_t stride = -static_cast<int64_t>(step);
    int64_t begin = 0;
    if (first >= dim)
    {
        begin = (first - static_cast<int64_t>(dim)) / stride + 1;
        if (begin >= length)
        {
            return AxisPlan{0, 0, 0, step};
        }
    }
    const int64_t src = first - begin * stride;
    if (src < 0)
    {
        return AxisPlan{0, 0, 0, step};
    }
    const int64_t valid = src / stride + 1;
    const int64_t rem = static_cast<int64_t>(length) - begin;
    const int64_t count = (rem < valid) ? rem : valid;
    return AxisPlan{static_cast<int32_t>(begin), static_cast<int32_t>(begin + count), static_cast<int32_t>(src), step};
}

static __aicore__ inline AxisPlan PlanAxis(int32_t start, int32_t step, int32_t dim, int32_t length, bool crop)
{
    if (length <= 0 || dim <= 0 || step == 0)
    {
        return AxisPlan{0, 0, 0, step};
    }
    const int64_t first =
        (start < 0) ? (static_cast<int64_t>(start) + static_cast<int64_t>(dim)) : static_cast<int64_t>(start);
    if (crop)
    {
        return (step > 0) ? PlanAxisCropPos(first, step, dim, length) : PlanAxisCropNeg(first, step, dim, length);
    }
    return (step > 0) ? PlanAxisPadPos(first, step, dim, length) : PlanAxisPadNeg(first, step, dim, length);
}

static __aicore__ inline void ComputeCoreRowSlice(const KernelTiling& tiling, uint64_t* startRow, uint64_t* endRow,
                                                  uint64_t* rowsPerBatch)
{
    *rowsPerBatch = static_cast<uint64_t>(tiling.s1) * static_cast<uint64_t>(tiling.s2);
    const uint64_t totalRows = static_cast<uint64_t>(tiling.batches) * (*rowsPerBatch);
    const uint64_t bid = static_cast<uint64_t>(AscendC::GetBlockIdx());
    const uint64_t bnum = static_cast<uint64_t>(AscendC::GetBlockNum());
    const uint64_t rowsPerCore = (bnum == 0ULL) ? totalRows : ((totalRows + bnum - 1ULL) / bnum);
    *startRow = bid * rowsPerCore;
    *endRow = ((*startRow + rowsPerCore) < totalRows) ? (*startRow + rowsPerCore) : totalRows;
}

#if defined(__DAV_C220_VEC__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline BatchMeta ReadNormalizedMeta(GM_ADDR starts, GM_ADDR steps, uint32_t batch,
                                                      const KernelTiling& tiling, bool normalize)
{
    const uint64_t byteOff = static_cast<uint64_t>(batch) * 12ULL;
    const volatile __gm__ int32_t* sp = reinterpret_cast<const volatile __gm__ int32_t*>(starts + byteOff);
    const volatile __gm__ int32_t* tp = reinterpret_cast<const volatile __gm__ int32_t*>(steps + byteOff);
    BatchMeta meta{sp[0], sp[1], sp[2], tp[0], tp[1], tp[2]};
    if (normalize)
    {
        if (meta.a < 0)
        {
            meta.a += static_cast<int32_t>(tiling.d1);
        }
        if (meta.b < 0)
        {
            meta.b += static_cast<int32_t>(tiling.d2);
        }
        if (meta.c < 0)
        {
            meta.c += static_cast<int32_t>(tiling.d3);
        }
    }
    return meta;
}

template <uint32_t ElemBytes>
static __aicore__ inline void LoadGmToUbBytes(uint32_t ubOff, GM_ADDR gmAddr, uint32_t bytes)
{
    if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(gmAddr) & 31ULL) == 0ULL)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(ubOff)),
                        reinterpret_cast<__gm__ void*>(gmAddr), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
    }
    else if constexpr (ElemBytes == 4U)
    {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(ubOff)),
                                  reinterpret_cast<__gm__ uint32_t*>(gmAddr), 0, 1, bytes, 0, 0, 0, 0);
    }
    else
    {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(ubOff)),
                                  reinterpret_cast<__gm__ uint16_t*>(gmAddr), 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void StoreUbToGmBytes(GM_ADDR gmAddr, uint32_t ubOff, uint32_t bytes)
{
    if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(gmAddr) & 31ULL) == 0ULL)
    {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmAddr),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(ubOff)), 0, 1,
                        static_cast<uint16_t>(bytes >> 5U), 0, 0);
    }
    else if constexpr (ElemBytes == 4U)
    {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(gmAddr),
                                  reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(ubOff)), 0, 1, bytes, 0, 0,
                                  0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(gmAddr),
                                  reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(ubOff)), 0, 1, bytes, 0, 0,
                                  0, 0);
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void WriteFill(GM_ADDR dst, uint32_t count)
{
    constexpr uint32_t kFillUb = 512U;
    constexpr uint32_t kFillElems = 256U / ElemBytes;
    while (count > 0U)
    {
        const uint32_t chunk = (count > kFillElems) ? kFillElems : count;
        StoreUbToGmBytes<ElemBytes>(dst, kFillUb, chunk * ElemBytes);
        dst += static_cast<uint64_t>(chunk) * ElemBytes;
        count -= chunk;
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void WriteContiguousRow(GM_ADDR src, GM_ADDR dst, int32_t srcStart, uint32_t count)
{
    constexpr uint32_t kSrcUb = 1024U;
    constexpr uint32_t kMaxChunk = 8192U;
    uint32_t off = 0U;
    while (off < count)
    {
        const uint32_t chunk = ((count - off) > kMaxChunk) ? kMaxChunk : (count - off);
        LoadGmToUbBytes<ElemBytes>(kSrcUb, src + (static_cast<uint64_t>(srcStart) + off) * ElemBytes,
                                   chunk * ElemBytes);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        StoreUbToGmBytes<ElemBytes>(dst + static_cast<uint64_t>(off) * ElemBytes, kSrcUb, chunk * ElemBytes);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        off += chunk;
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void WriteStridedRow(GM_ADDR src, GM_ADDR dst, const AxisPlan& cols)
{
    const uint32_t count = static_cast<uint32_t>(cols.end - cols.begin);
    if (cols.step == 1)
    {
        WriteContiguousRow<ElemBytes>(src, dst, cols.source, count);
        return;
    }
    using Word = typename std::conditional<ElemBytes == 4U, uint32_t, uint16_t>::type;
    constexpr uint32_t kOutUb = 768U;
    constexpr uint32_t kSrcUb = 1024U;
    constexpr uint32_t kCapacity = 65536U / ElemBytes;

    const int64_t step = cols.step;
    const uint64_t stride = (step < 0) ? static_cast<uint64_t>(-step) : static_cast<uint64_t>(step);
    const uint32_t maxCount = (stride >= kCapacity) ? 1U : static_cast<uint32_t>(1U + (kCapacity - 1U) / stride);
    const uint32_t chunkMax = (maxCount < 64U) ? maxCount : 64U;
    const __ubuf__ Word* input = reinterpret_cast<const __ubuf__ Word*>(static_cast<uint64_t>(kSrcUb));
    __ubuf__ Word* output = reinterpret_cast<__ubuf__ Word*>(static_cast<uint64_t>(kOutUb));

    uint32_t off = 0U;
    while (off < count)
    {
        const uint32_t n = ((count - off) < chunkMax) ? (count - off) : chunkMax;
        const int64_t first = static_cast<int64_t>(cols.source) + static_cast<int64_t>(off) * step;
        const int64_t last = first + static_cast<int64_t>(n - 1U) * step;
        const int64_t low = (first < last) ? first : last;
        const uint32_t span = 1U + static_cast<uint32_t>((n - 1U) * stride);
        LoadGmToUbBytes<ElemBytes>(kSrcUb, src + static_cast<uint64_t>(low) * ElemBytes, span * ElemBytes);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        int64_t idx = first - low;
        for (uint32_t i = 0U; i < n; ++i)
        {
            output[i] = input[static_cast<uint32_t>(idx)];
            idx += step;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreUbToGmBytes<ElemBytes>(dst + static_cast<uint64_t>(off) * ElemBytes, kOutUb, n * ElemBytes);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        off += n;
    }
}

static __aicore__ inline void InitPadFillBuffer(uint32_t fillBits)
{
    const uint64_t pair = static_cast<uint64_t>(fillBits) | (static_cast<uint64_t>(fillBits) << 32U);
    __ubuf__ uint64_t* block = reinterpret_cast<__ubuf__ uint64_t*>(512ULL);
    for (uint32_t i = 0U; i < 32U; ++i)
    {
        block[i] = pair;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
}

template <uint32_t ElemBytes>
static __aicore__ inline void CopyRowOrFill(GM_ADDR x, GM_ADDR dst, uint64_t inBase, uint64_t pitch, Shape3D shape,
                                            uint32_t a, uint32_t b, const AxisPlan& pa, const AxisPlan& pb,
                                            const AxisPlan& pc, bool crop)
{
    const bool valid = (static_cast<int32_t>(a) >= pa.begin && static_cast<int32_t>(a) < pa.end &&
                        static_cast<int32_t>(b) >= pb.begin && static_cast<int32_t>(b) < pb.end && pc.begin < pc.end);
    if (!valid)
    {
        if (!crop)
        {
            WriteFill<ElemBytes>(dst, static_cast<uint32_t>(shape.s3));
        }
        return;
    }
    const int64_t z = static_cast<int64_t>(pa.source) + static_cast<int64_t>(a - pa.begin) * pa.step;
    const int64_t h = static_cast<int64_t>(pb.source) + static_cast<int64_t>(b - pb.begin) * pb.step;
    if (pc.begin > 0)
    {
        WriteFill<ElemBytes>(dst, static_cast<uint32_t>(pc.begin));
    }
    const uint64_t srcElemOff =
        inBase + static_cast<uint64_t>(z) * pitch + static_cast<uint64_t>(h) * static_cast<uint64_t>(shape.d3);
    WriteStridedRow<ElemBytes>(x + srcElemOff * ElemBytes, dst + static_cast<uint64_t>(pc.begin) * ElemBytes, pc);
    if (pc.end < shape.s3)
    {
        WriteFill<ElemBytes>(dst + static_cast<uint64_t>(pc.end) * ElemBytes, static_cast<uint32_t>(shape.s3 - pc.end));
    }
}

template <uint32_t ElemBytes>
static __aicore__ void RunRowDmaBatch(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const KernelTiling& tiling,
                                      uint32_t batch, uint64_t firstRow, uint64_t rowCount, bool crop,
                                      uint32_t fillBits)
{
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    const Shape3D shape = MakeShape(tiling);
    const BatchMeta meta = ReadNormalizedMeta(starts, steps, batch, tiling, false);
    const AxisPlan pa = PlanAxis(meta.a, meta.t0, shape.d1, shape.s1, crop);
    const AxisPlan pb = PlanAxis(meta.b, meta.t1, shape.d2, shape.s2, crop);
    const AxisPlan pc = PlanAxis(meta.c, meta.t2, shape.d3, shape.s3, crop);
    if (!crop)
    {
        InitPadFillBuffer(fillBits);
    }

    const uint64_t pitch = static_cast<uint64_t>(shape.d2) * static_cast<uint64_t>(shape.d3);
    const uint64_t inBase = static_cast<uint64_t>(batch) * static_cast<uint64_t>(shape.d1) * pitch;
    const uint64_t outBase =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(shape.s1) * static_cast<uint64_t>(shape.s2);
    uint32_t a = static_cast<uint32_t>(firstRow / static_cast<uint64_t>(shape.s2));
    uint32_t b = static_cast<uint32_t>(firstRow % static_cast<uint64_t>(shape.s2));
    GM_ADDR dst = y + (outBase + firstRow) * static_cast<uint64_t>(shape.s3) * ElemBytes;

    for (uint64_t row = 0ULL; row < rowCount; ++row)
    {
        CopyRowOrFill<ElemBytes>(x, dst, inBase, pitch, shape, a, b, pa, pb, pc, crop);
        dst += static_cast<uint64_t>(shape.s3) * ElemBytes;
        ++b;
        if (b == static_cast<uint32_t>(shape.s2))
        {
            b = 0U;
            ++a;
        }
    }
    pipe_barrier(PIPE_ALL);
}

template <uint32_t ElemBytes>
static __aicore__ inline void RunPartitionedCropFallback(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                         const KernelTiling& tiling, uint32_t batch, uint32_t part,
                                                         uint32_t parts)
{
    if (parts == 0U)
    {
        return;
    }
    const uint64_t totalRows = static_cast<uint64_t>(tiling.s1) * static_cast<uint64_t>(tiling.s2);
    const uint64_t rPer = totalRows / parts;
    const uint64_t rExtra = totalRows % parts;
    const uint64_t rStart = static_cast<uint64_t>(part) * rPer + ((part < rExtra) ? part : rExtra);
    const uint64_t rCnt = rPer + ((part < rExtra) ? 1ULL : 0ULL);
    if (rCnt > 0ULL)
    {
        RunRowDmaBatch<ElemBytes>(x, starts, steps, y, tiling, batch, rStart, rCnt, true, 0U);
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void RunFourStageCopy(GM_ADDR src, GM_ADDR dst, uint32_t cntBlocks)
{
    const uint32_t b0u = (cntBlocks >= 1024U) ? 256U : 128U;
    const uint32_t b3u = (cntBlocks >= 1024U) ? 128U : 64U;
    const uint32_t mid = cntBlocks - b0u - b3u;
    const uint32_t b1u = mid >> 1U;
    const uint32_t b2u = mid - b1u;
    const uint64_t o1 = static_cast<uint64_t>(b0u) << 5U;
    const uint64_t o2 = o1 + (static_cast<uint64_t>(b1u) << 5U);
    const uint64_t o3 = o2 + (static_cast<uint64_t>(b2u) << 5U);

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0ULL), reinterpret_cast<__gm__ void*>(src), 0, 1,
                    static_cast<uint16_t>(b0u), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(o1), reinterpret_cast<__gm__ void*>(src + o1), 0, 1,
                    static_cast<uint16_t>(b1u), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(o2), reinterpret_cast<__gm__ void*>(src + o2), 0, 1,
                    static_cast<uint16_t>(b2u), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(o3), reinterpret_cast<__gm__ void*>(src + o3), 0, 1,
                    static_cast<uint16_t>(b3u), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(0ULL), 0, 1,
                    static_cast<uint16_t>(b0u), 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst + o1), reinterpret_cast<__ubuf__ void*>(o1), 0, 1,
                    static_cast<uint16_t>(b1u), 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst + o2), reinterpret_cast<__ubuf__ void*>(o2), 0, 1,
                    static_cast<uint16_t>(b2u), 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst + o3), reinterpret_cast<__ubuf__ void*>(o3), 0, 1,
                    static_cast<uint16_t>(b3u), 0, 0);
}

static __aicore__ inline void RunRingCopyTile(GM_ADDR src, GM_ADDR dst, uint32_t tileIdx, uint32_t slot,
                                              event_t curEvent, uint32_t nextSlot, event_t nextEvent, uint32_t nTiles,
                                              uint32_t nMid, uint32_t full, uint32_t tail, uint64_t tailOff)
{
    constexpr uint32_t kTileBlks = 512U;
    constexpr uint64_t kTileBytes = static_cast<uint64_t>(kTileBlks) << 5U;

    if (tileIdx + 2U < nTiles)
    {
        const uint32_t nx = tileIdx + 2U;
        if (nx >= 4U)
        {
            wait_flag(PIPE_MTE3, PIPE_MTE2, nextEvent);
        }
        const uint64_t nOff = (nx <= nMid) ? (8192ULL + static_cast<uint64_t>(nx - 1U) * kTileBytes) : tailOff;
        const uint16_t nb =
            (nx <= nMid) ? static_cast<uint16_t>((nx <= full) ? kTileBlks : tail) : static_cast<uint16_t>(128U);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(nextSlot) * kTileBytes),
                        reinterpret_cast<__gm__ void*>(src + nOff), 0, 1, nb, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, nextEvent);
    }

    const uint64_t cOff =
        (tileIdx == 0U) ? 0ULL
                        : ((tileIdx <= nMid) ? (8192ULL + static_cast<uint64_t>(tileIdx - 1U) * kTileBytes) : tailOff);
    const uint16_t cb = (tileIdx == 0U)
                            ? static_cast<uint16_t>(256U)
                            : ((tileIdx <= nMid) ? static_cast<uint16_t>((tileIdx <= full) ? kTileBlks : tail)
                                                 : static_cast<uint16_t>(128U));
    wait_flag(PIPE_MTE2, PIPE_MTE3, curEvent);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst + cOff),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(slot) * kTileBytes), 0, 1, cb, 0, 0);
    if (tileIdx + 4U < nTiles)
    {
        set_flag(PIPE_MTE3, PIPE_MTE2, curEvent);
    }
}

static __aicore__ inline void RunRingCopy(GM_ADDR src, GM_ADDR dst, uint32_t cntBlocks)
{
    constexpr uint32_t kTileBlks = 512U;
    constexpr uint64_t kTileBytes = static_cast<uint64_t>(kTileBlks) << 5U;

    const uint32_t midBlks = cntBlocks - 384U;
    const uint32_t full = midBlks >> 9U;
    const uint32_t tail = midBlks & 511U;
    const uint32_t nMid = (midBlks + 511U) >> 9U;
    const uint32_t nTiles = nMid + 2U;
    const uint64_t tailOff = static_cast<uint64_t>(cntBlocks - 128U) << 5U;

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0ULL), reinterpret_cast<__gm__ void*>(src), 0, 1, 256U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    const uint16_t b1 = static_cast<uint16_t>((1U <= full) ? kTileBlks : tail);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kTileBytes), reinterpret_cast<__gm__ void*>(src + 8192ULL), 0, 1,
                    b1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

    for (uint32_t i = 0U; i < nTiles; i += 4U)
    {
        RunRingCopyTile(src, dst, i, 0U, EVENT_ID0, 2U, EVENT_ID2, nTiles, nMid, full, tail, tailOff);
        if (i + 1U < nTiles)
        {
            RunRingCopyTile(src, dst, i + 1U, 1U, EVENT_ID1, 3U, EVENT_ID3, nTiles, nMid, full, tail, tailOff);
        }
        if (i + 2U < nTiles)
        {
            RunRingCopyTile(src, dst, i + 2U, 2U, EVENT_ID2, 0U, EVENT_ID0, nTiles, nMid, full, tail, tailOff);
        }
        if (i + 3U < nTiles)
        {
            RunRingCopyTile(src, dst, i + 3U, 3U, EVENT_ID3, 1U, EVENT_ID1, nTiles, nMid, full, tail, tailOff);
        }
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void RunFullVolumePath(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                const KernelTiling& tiling)
{
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(starts), static_cast<int16_t>(0));
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(steps), static_cast<int16_t>(0));
    const BatchMeta meta = ReadNormalizedMeta(starts, steps, 0U, tiling, true);
    const uint32_t part = get_block_idx();
    const uint32_t workers = get_block_num();
    if (meta.a != 0 || meta.b != 0 || meta.c != 0 || meta.t0 != 1 || meta.t1 != 1 || meta.t2 != 1)
    {
        RunPartitionedCropFallback<ElemBytes>(x, starts, steps, y, tiling, 0U, part, workers);
        return;
    }
    const uint32_t pitchBlocks = tiling.param0;
    const uint32_t cntBlocks = (part + 1U == workers) ? tiling.param1 : pitchBlocks;
    const uint64_t byteOffset = (static_cast<uint64_t>(part) * static_cast<uint64_t>(pitchBlocks)) << 5U;
    RunFourStageCopy<ElemBytes>(x + byteOffset, y + byteOffset, cntBlocks);
}

template <uint32_t ElemBytes>
static __aicore__ inline void RunFullTailPath(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                              const KernelTiling& tiling, bool useRing)
{
    const uint32_t partsPerBatch = tiling.param0;
    if (partsPerBatch == 0U)
    {
        return;
    }
    const uint32_t blockIdx = get_block_idx();
    const uint32_t batch = blockIdx / partsPerBatch;
    const uint32_t part = blockIdx - batch * partsPerBatch;

    const BatchMeta meta = ReadNormalizedMeta(starts, steps, batch, tiling, true);
    const uint32_t x0 = static_cast<uint32_t>(meta.a);
    if (meta.b != 0 || meta.c != 0 || x0 > (tiling.d1 - tiling.s1) || meta.t0 != 1 || meta.t1 != 1 || meta.t2 != 1)
    {
        RunPartitionedCropFallback<ElemBytes>(x, starts, steps, y, tiling, batch, part, partsPerBatch);
        return;
    }

    const uint32_t per = tiling.param1;
    const uint32_t extra = tiling.param2 & 0xFFFFU;
    const uint32_t unitShift = tiling.param2 >> 16U;
    const uint32_t planeBlks = tiling.param3;
    const uint32_t startBlk = (part * per + ((part < extra) ? part : extra)) << unitShift;
    const uint32_t cntBlks = (per + ((part < extra) ? 1U : 0U)) << unitShift;
    const uint64_t srcBlkOff = (static_cast<uint64_t>(batch) * tiling.d1 + x0) * planeBlks + startBlk;
    const uint64_t dstBlkOff = static_cast<uint64_t>(batch) * tiling.s1 * planeBlks + startBlk;
    if (useRing)
    {
        RunRingCopy(x + (srcBlkOff << 5U), y + (dstBlkOff << 5U), cntBlks);
    }
    else
    {
        RunFourStageCopy<ElemBytes>(x + (srcBlkOff << 5U), y + (dstBlkOff << 5U), cntBlks);
    }
}

static __aicore__ inline void CompactAndStoreWideStage(GM_ADDR dst, uint32_t outUb, uint32_t inUb, uint32_t planes,
                                                       uint32_t s2, uint32_t rowBytes, uint32_t pitch, event_t ev)
{
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    vcopy(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(outUb)),
          reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(inUb)), static_cast<uint8_t>(planes * s2), 1, 1,
          static_cast<uint8_t>(rowBytes >> 5U), static_cast<uint8_t>(pitch >> 5U));
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(outUb)),
                    0, 1, static_cast<uint16_t>((planes * s2 * rowBytes) >> 5U), 0, 0);
}

static __aicore__ inline void ExecuteWideCropStages(GM_ADDR src, GM_ADDR dst, uint32_t count, uint32_t s2,
                                                    uint32_t pitch, uint32_t rowBytes, uint32_t planeBytes,
                                                    uint64_t planePitch, uint32_t gapBlks, uint32_t colOff)
{
    const uint32_t pa = (count > 3U) ? (count / 4U) : 1U;
    const uint32_t rem = count - pa;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0ULL), reinterpret_cast<__gm__ void*>(src), 0,
                    static_cast<uint16_t>(pa), static_cast<uint16_t>(planeBytes >> 5U), static_cast<uint16_t>(gapBlks),
                    0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (rem > 0U)
    {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(pa) * planeBytes),
                        reinterpret_cast<__gm__ void*>(src + static_cast<uint64_t>(pa) * planePitch), 0,
                        static_cast<uint16_t>(rem), static_cast<uint16_t>(planeBytes >> 5U),
                        static_cast<uint16_t>(gapBlks), 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    const uint32_t lanes = rowBytes >> 1U;
    const uint64_t low = (lanes >= 64U) ? ~0ULL : ((1ULL << lanes) - 1ULL);
    const uint64_t high = (lanes <= 64U) ? 0ULL : ((lanes >= 128U) ? ~0ULL : ((1ULL << (lanes - 64U)) - 1ULL));
    const uint32_t outUb = count * planeBytes;
    set_mask_norm();
    set_vector_mask(high, low);
    CompactAndStoreWideStage(dst, outUb, colOff, pa, s2, rowBytes, pitch, EVENT_ID0);
    if (rem > 0U)
    {
        const uint32_t outRemBytes = pa * s2 * rowBytes;
        CompactAndStoreWideStage(dst + outRemBytes, outUb + outRemBytes, pa * planeBytes + colOff, rem, s2, rowBytes,
                                 pitch, EVENT_ID1);
    }
    set_vector_mask(~0ULL, ~0ULL);
}

template <uint32_t ElemBytes>
static __aicore__ inline void RunWideAlignedCropPath(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                     const KernelTiling& tiling)
{
    const uint32_t parts = tiling.param0;
    if (parts == 0U)
    {
        return;
    }
    const uint32_t blockIdx = get_block_idx();
    const uint32_t batch = blockIdx / parts;
    const uint32_t part = blockIdx - batch * parts;
    const uint32_t first = tiling.param1 * part + ((part < tiling.param2) ? part : tiling.param2);
    const uint32_t count = tiling.param1 + ((part < tiling.param2) ? 1U : 0U);

    const BatchMeta meta = ReadNormalizedMeta(starts, steps, batch, tiling, true);
    const uint32_t ua = static_cast<uint32_t>(meta.a);
    const uint32_t ub = static_cast<uint32_t>(meta.b);
    const uint32_t uc = static_cast<uint32_t>(meta.c);
    if (meta.t0 != 1 || meta.t1 != 1 || meta.t2 != 1 || ua > tiling.d1 - tiling.s1 || ub > tiling.d2 - tiling.s2 ||
        uc > tiling.d3 - tiling.s3 || ((uc * ElemBytes) & 31U) != 0U)
    {
        RunRowDmaBatch<ElemBytes>(x, starts, steps, y, tiling, batch, static_cast<uint64_t>(first) * tiling.s2,
                                  static_cast<uint64_t>(count) * tiling.s2, true, 0U);
        return;
    }

    const uint32_t pitch = tiling.d3 * ElemBytes;
    const uint32_t rowBytes = tiling.s3 * ElemBytes;
    const uint32_t planeBytes = tiling.s2 * pitch;
    const uint64_t planePitch = static_cast<uint64_t>(tiling.d2) * pitch;
    GM_ADDR src =
        x + (static_cast<uint64_t>(batch) * tiling.d1 + ua + first) * planePitch + static_cast<uint64_t>(ub) * pitch;
    GM_ADDR dst = y + static_cast<uint64_t>(batch * tiling.s1 + first) * tiling.s2 * rowBytes;
    ExecuteWideCropStages(src, dst, count, tiling.s2, pitch, rowBytes, planeBytes, planePitch, tiling.param3,
                          uc * ElemBytes);
}

static __aicore__ inline void BuildVreduceRowMask(uint32_t maskUb, uint32_t totalRows, uint32_t d3, uint32_t s3,
                                                  uint32_t uc)
{
    uint64_t m64 = ((1ULL << s3) - 1ULL) << uc;
    if (d3 == 32U)
    {
        m64 |= (m64 << 32U);
    }
    else if (d3 == 16U)
    {
        m64 *= 0x0001000100010001ULL;
    }
    const uint32_t maskWords = (totalRows * d3 + 31U) >> 5U;
    const uint8_t dupRep = static_cast<uint8_t>((maskWords + 63U) >> 6U);
    set_mask_norm();
    set_vector_mask(0ULL, 0x5555555555555555ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(maskUb)), static_cast<uint32_t>(m64), dupRep,
               1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(maskUb)), static_cast<uint32_t>(m64 >> 32U),
               dupRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void RunBatchStripVreducePath(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                       const KernelTiling& tiling)
{
    const uint32_t batch = get_block_idx();
    const BatchMeta meta = ReadNormalizedMeta(starts, steps, batch, tiling, true);
    const uint32_t ua = static_cast<uint32_t>(meta.a);
    const uint32_t ub = static_cast<uint32_t>(meta.b);
    const uint32_t uc = static_cast<uint32_t>(meta.c);
    if (meta.t0 != 1 || meta.t1 != 1 || meta.t2 != 1 || ua > tiling.d1 - tiling.s1 || ub > tiling.d2 - tiling.s2 ||
        uc > tiling.d3 - tiling.s3)
    {
        RunRowDmaBatch<4U>(x, starts, steps, y, tiling, batch, 0ULL, static_cast<uint64_t>(tiling.s1) * tiling.s2, true,
                           0U);
        return;
    }

    constexpr uint32_t kOutUb = 65536U;
    constexpr uint32_t kMaskUb = 131072U;
    const uint32_t d3Blks = tiling.d3 >> 3U;
    const uint64_t srcRow = (static_cast<uint64_t>(batch) * tiling.d1 + ua) * tiling.d2 + static_cast<uint64_t>(ub);
    GM_ADDR src = x + srcRow * (tiling.d3 << 2U);
    GM_ADDR dst = y + static_cast<uint64_t>(batch) * (static_cast<uint64_t>(tiling.param0) << 5U);

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0ULL), reinterpret_cast<__gm__ void*>(src), 0,
                    static_cast<uint16_t>(tiling.s1), static_cast<uint16_t>(tiling.s2 * d3Blks),
                    static_cast<uint16_t>(tiling.param1), 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t totalRows = tiling.s1 * tiling.s2;
    BuildVreduceRowMask(kMaskUb, totalRows, tiling.d3, tiling.s3, uc);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(totalRows) * tiling.d3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(kOutUb)),
              reinterpret_cast<__ubuf__ uint32_t*>(0ULL),
              reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(kMaskUb)), 1, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(kOutUb)), 0, 1,
                    static_cast<uint16_t>(tiling.param0), 0, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ inline void RunSmallAlignedPadPath(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                     const KernelTiling& tiling)
{
    const BatchMeta meta = ReadNormalizedMeta(starts, steps, 0U, tiling, false);
    const AxisPlan pa =
        PlanAxis(meta.a, meta.t0, static_cast<int32_t>(tiling.d1), static_cast<int32_t>(tiling.s1), false);
    const AxisPlan pb =
        PlanAxis(meta.b, meta.t1, static_cast<int32_t>(tiling.d2), static_cast<int32_t>(tiling.s2), false);
    const AxisPlan pc =
        PlanAxis(meta.c, meta.t2, static_cast<int32_t>(tiling.d3), static_cast<int32_t>(tiling.s3), false);
    if (pa.begin >= pa.end || pb.begin >= pb.end || pc.begin >= pc.end)
    {
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(0ULL), tiling.fillBits32, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(y), reinterpret_cast<__ubuf__ void*>(0ULL), 0, 1,
                        static_cast<uint16_t>(tiling.param0), 0, 0);
        set_vector_mask(~0ULL, ~0ULL);
        return;
    }
    RunRowDmaBatch<4U>(x, starts, steps, y, tiling, 0U, 0ULL, static_cast<uint64_t>(tiling.s1) * tiling.s2, false,
                       tiling.fillBits32);
}

template <uint32_t ElemBytes>
static __aicore__ inline void RunGeneralPath(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                             const KernelTiling& tiling)
{
    uint64_t startRow = 0ULL;
    uint64_t endRow = 0ULL;
    uint64_t rowsPerBatch = 0ULL;
    ComputeCoreRowSlice(tiling, &startRow, &endRow, &rowsPerBatch);
    if (startRow >= endRow || rowsPerBatch == 0ULL)
    {
        return;
    }
    const bool crop = (tiling.cropFlag != 0U);
    uint64_t cur = startRow;
    uint64_t rem = endRow - startRow;
    while (rem > 0ULL)
    {
        const uint32_t batch = static_cast<uint32_t>(cur / rowsPerBatch);
        const uint64_t first = cur - static_cast<uint64_t>(batch) * rowsPerBatch;
        const uint64_t take = ((rowsPerBatch - first) < rem) ? (rowsPerBatch - first) : rem;
        RunRowDmaBatch<ElemBytes>(x, starts, steps, y, tiling, batch, first, take, crop, tiling.fillBits32);
        cur += take;
        rem -= take;
    }
}

template <uint32_t ElemBytes>
static __aicore__ inline void ExecuteBodySliceExtract(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                      const KernelTiling& tiling)
{
    if (tiling.batches == 0U || tiling.s1 == 0U || tiling.s2 == 0U || tiling.s3 == 0U)
    {
        return;
    }
    switch (tiling.pathKey)
    {
        case kPathFullVolume:
            RunFullVolumePath<ElemBytes>(x, starts, steps, y, tiling);
            return;
        case kPathFullTail:
            RunFullTailPath<ElemBytes>(x, starts, steps, y, tiling, false);
            return;
        case kPathFullTailRing:
            RunFullTailPath<ElemBytes>(x, starts, steps, y, tiling, true);
            return;
        case kPathWideAlignedCrop:
            RunWideAlignedCropPath<ElemBytes>(x, starts, steps, y, tiling);
            return;
        case kPathBatchStripVreduce:
            if constexpr (ElemBytes == 4U)
            {
                RunBatchStripVreducePath(x, starts, steps, y, tiling);
                return;
            }
            break;
        case kPathSmallAlignedPad:
            if constexpr (ElemBytes == 4U)
            {
                RunSmallAlignedPadPath(x, starts, steps, y, tiling);
                return;
            }
            break;
        default:
            break;
    }
    RunGeneralPath<ElemBytes>(x, starts, steps, y, tiling);
}

#else

template <uint32_t ElemBytes>
class PortableBodySliceKernel
{
   public:
    using ElemT = typename std::conditional<ElemBytes == 4U, uint32_t, uint16_t>::type;
    static constexpr uint32_t kOutChunk = 4096U;
    static constexpr uint32_t kInMax = 8192U;
    static constexpr uint32_t kGrp = 32U / ElemBytes;

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const KernelTiling& tiling)
    {
        uint64_t startRow = 0ULL;
        uint64_t endRow = 0ULL;
        uint64_t rowsPerBatch = 0ULL;
        ComputeCoreRowSlice(tiling, &startRow, &endRow, &rowsPerBatch);
        if (startRow >= endRow || rowsPerBatch == 0ULL)
        {
            return;
        }
        InitBuffers(x, starts, steps, y, tiling);
        for (uint64_t globalRow = startRow; globalRow < endRow; ++globalRow)
        {
            const uint32_t batch = static_cast<uint32_t>(globalRow / rowsPerBatch);
            const uint32_t rInBatch = static_cast<uint32_t>(globalRow - static_cast<uint64_t>(batch) * rowsPerBatch);
            if (batch != curBatch_)
            {
                LoadBatchPlans(batch);
            }
            ProcessSingleRow(batch, rInBatch, rowsPerBatch);
        }
    }

   private:
    __aicore__ inline void InitBuffers(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const KernelTiling& tiling)
    {
        shape_ = MakeShape(tiling);
        crop_ = (tiling.cropFlag != 0U);
        fillVal_ = static_cast<ElemT>(tiling.fillBits32);
        pipe_.InitBuffer(metaBuf_, 16U * sizeof(int32_t));
        pipe_.InitBuffer(outBuf_, kOutChunk * ElemBytes);
        pipe_.InitBuffer(inBuf_, kInMax * ElemBytes);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElemT*>(x));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ElemT*>(y));
        sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(starts));
        tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(steps));
    }

    __aicore__ inline void LoadBatchPlans(uint32_t batch)
    {
        curBatch_ = batch;
        AscendC::LocalTensor<int32_t> metaUb = metaBuf_.Get<int32_t>();
        AscendC::DataCopyExtParams mp{1, 12, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> mpad{true, 0, 5, 0};
        AscendC::DataCopyPad(metaUb, sGm_[static_cast<uint64_t>(batch) * 3ULL], mp, mpad);
        AscendC::DataCopyPad(metaUb[8], tGm_[static_cast<uint64_t>(batch) * 3ULL], mp, mpad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        pa_ = PlanAxis(metaUb.GetValue(0), metaUb.GetValue(8), shape_.d1, shape_.s1, crop_);
        pb_ = PlanAxis(metaUb.GetValue(1), metaUb.GetValue(9), shape_.d2, shape_.s2, crop_);
        pc_ = PlanAxis(metaUb.GetValue(2), metaUb.GetValue(10), shape_.d3, shape_.s3, crop_);
        const int32_t absStep = (pc_.step > 0) ? pc_.step : -pc_.step;
        maxSpanCnt_ = (absStep > 0) ? (static_cast<int32_t>(kInMax - 1U) / absStep + 1) : 1;
    }

    __aicore__ inline void GatherValidSpan(AscendC::LocalTensor<ElemT>& outUb, uint64_t inRowBase, int32_t k0,
                                           int32_t vStart, int32_t vEnd)
    {
        AscendC::LocalTensor<ElemT> inUb = inBuf_.Get<ElemT>();
        int32_t cur = vStart;
        while (cur < vEnd)
        {
            const int32_t rem = vEnd - cur;
            const int32_t take = (rem > maxSpanCnt_) ? maxSpanCnt_ : rem;
            const int32_t ik0 = pc_.source + (cur - pc_.begin) * pc_.step;
            const int32_t ik1 = ik0 + (take - 1) * pc_.step;
            const int32_t lo = (ik0 < ik1) ? ik0 : ik1;
            const int32_t hi = (ik0 > ik1) ? ik0 : ik1;
            const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
            const uint8_t rightPad = static_cast<uint8_t>((kGrp - (span & (kGrp - 1U))) & (kGrp - 1U));
            AscendC::DataCopyExtParams ip{1, span * ElemBytes, 0, 0, 0};
            AscendC::DataCopyPadExtParams<ElemT> ipad{rightPad != 0U, 0, rightPad, static_cast<ElemT>(0)};
            AscendC::DataCopyPad(inUb, xGm_[inRowBase + static_cast<uint64_t>(lo)], ip, ipad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (int32_t idx = 0; idx < take; ++idx)
            {
                outUb.SetValue((cur - k0) + idx, inUb.GetValue((ik0 + idx * pc_.step) - lo));
            }
            cur += take;
        }
    }

    __aicore__ inline void ProcessRowChunk(uint64_t inRowBase, uint64_t outRowBase, bool rowValid, int32_t k0,
                                           int32_t kLen)
    {
        AscendC::LocalTensor<ElemT> outUb = outBuf_.Get<ElemT>();
        const int32_t vStart = (k0 > pc_.begin) ? k0 : pc_.begin;
        const int32_t vEnd = ((k0 + kLen) < pc_.end) ? (k0 + kLen) : pc_.end;
        for (int32_t idx = 0; idx < kLen; ++idx)
        {
            outUb.SetValue(idx, fillVal_);
        }
        if (rowValid && vStart < vEnd)
        {
            GatherValidSpan(outUb, inRowBase, k0, vStart, vEnd);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams op{1, static_cast<uint32_t>(kLen) * ElemBytes, 0, 0, 0};
        AscendC::DataCopyPad(yGm_[outRowBase + static_cast<uint64_t>(k0)], outUb, op);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void ProcessSingleRow(uint32_t batch, uint32_t rInBatch, uint64_t rowsPerBatch)
    {
        const uint32_t oi = rInBatch / static_cast<uint32_t>(shape_.s2);
        const uint32_t oj = rInBatch - oi * static_cast<uint32_t>(shape_.s2);
        const bool rowValid =
            (static_cast<int32_t>(oi) >= pa_.begin && static_cast<int32_t>(oi) < pa_.end &&
             static_cast<int32_t>(oj) >= pb_.begin && static_cast<int32_t>(oj) < pb_.end && pc_.begin < pc_.end);
        const uint64_t inPlane = static_cast<uint64_t>(shape_.d2) * static_cast<uint64_t>(shape_.d3);
        const uint64_t inRowBase =
            rowValid
                ? (static_cast<uint64_t>(batch) * static_cast<uint64_t>(shape_.d1) * inPlane +
                   static_cast<uint64_t>(pa_.source + (static_cast<int32_t>(oi) - pa_.begin) * pa_.step) * inPlane +
                   static_cast<uint64_t>(pb_.source + (static_cast<int32_t>(oj) - pb_.begin) * pb_.step) *
                       static_cast<uint64_t>(shape_.d3))
                : 0ULL;
        const uint64_t outRowBase =
            (static_cast<uint64_t>(batch) * rowsPerBatch + rInBatch) * static_cast<uint64_t>(shape_.s3);
        for (int32_t k0 = 0; k0 < shape_.s3; k0 += static_cast<int32_t>(kOutChunk))
        {
            const int32_t kLen = ((shape_.s3 - k0) < static_cast<int32_t>(kOutChunk)) ? (shape_.s3 - k0)
                                                                                      : static_cast<int32_t>(kOutChunk);
            ProcessRowChunk(inRowBase, outRowBase, rowValid, k0, kLen);
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inBuf_;
    AscendC::GlobalTensor<ElemT> xGm_;
    AscendC::GlobalTensor<ElemT> yGm_;
    AscendC::GlobalTensor<int32_t> sGm_;
    AscendC::GlobalTensor<int32_t> tGm_;
    Shape3D shape_{0, 0, 0, 0, 0, 0};
    AxisPlan pa_{0, 0, 0, 1};
    AxisPlan pb_{0, 0, 0, 1};
    AxisPlan pc_{0, 0, 0, 1};
    uint32_t curBatch_ = 0xFFFFFFFFU;
    int32_t maxSpanCnt_ = 1;
    bool crop_ = false;
    ElemT fillVal_ = 0;
};

template <uint32_t ElemBytes>
static __aicore__ inline void ExecuteBodySliceExtract(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
                                                      const KernelTiling& tiling)
{
    if (tiling.batches == 0U || tiling.s1 == 0U || tiling.s2 == 0U || tiling.s3 == 0U)
    {
        return;
    }
    PortableBodySliceKernel<ElemBytes> op;
    op.Run(x, starts, steps, y, tiling);
}

#endif  // __DAV_C220_VEC__ && !ASCENDC_CPU_DEBUG

static __aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.batches = raw->batches;
    plan.d1 = raw->d1;
    plan.d2 = raw->d2;
    plan.d3 = raw->d3;
    plan.s1 = raw->s1;
    plan.s2 = raw->s2;
    plan.s3 = raw->s3;
    plan.cropFlag = raw->cropFlag;
    plan.fillBits32 = raw->fillBits32;
    plan.dtypeFlag = raw->dtypeFlag;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    plan.param0 = raw->param0;
    plan.param1 = raw->param1;
    plan.param2 = raw->param2;
    plan.param3 = raw->param3;
    return plan;
}

}  // namespace bse_impl

#ifndef GEOMETRY_OPP
extern "C" __global__ __aicore__ void body_slice_extract_kernel(GM_ADDR x, GM_ADDR starts, GM_ADDR sizes, GM_ADDR steps,
                                                                GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)sizes;
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const __gm__ bse_impl::KernelTiling* raw = reinterpret_cast<const __gm__ bse_impl::KernelTiling*>(tiling);
    const bse_impl::KernelTiling plan = bse_impl::LoadKernelTiling(raw);
    if (plan.dtypeFlag == 1U)
    {
        bse_impl::ExecuteBodySliceExtract<2U>(x, starts, steps, y, plan);
    }
    else
    {
        bse_impl::ExecuteBodySliceExtract<4U>(x, starts, steps, y, plan);
    }
}
#endif
