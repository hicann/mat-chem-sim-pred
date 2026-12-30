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

namespace bpm_impl
{

using namespace AscendC;

constexpr uint32_t kMaxBuckets = 16U;
constexpr uint32_t kChunkSeqs = 1024U;
constexpr uint32_t kDataBufBytes = 16384U;

enum PathId : uint32_t
{
    kEmpty = 0U,
    kDenseSingle = 1U,
    kGeneralPack = 2U,
};

struct KernelTiling
{
    uint32_t batch, rows, channels, groups, cap;
    uint32_t buckets, isHalf, padBits, pathKey, blockDim;
};

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline KernelTiling LoadKernelTiling(const __gm__ KernelTiling* raw)
{
    KernelTiling plan{};
    plan.batch = raw->batch;
    plan.rows = raw->rows;
    plan.channels = raw->channels;
    plan.groups = raw->groups;
    plan.cap = raw->cap;
    plan.buckets = raw->buckets;
    plan.isHalf = raw->isHalf;
    plan.padBits = raw->padBits;
    plan.pathKey = raw->pathKey;
    plan.blockDim = raw->blockDim;
    return plan;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void LoadI32(__ubuf__ int32_t* dst, __gm__ int32_t* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void StoreI32(__gm__ int32_t* dst, __ubuf__ int32_t* src, uint32_t count)
{
    if (count == 0U)
    {
        return;
    }
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0, 0);
}

__aicore__ inline void LoadBytes(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    if (bytes == 0U)
    {
        return;
    }
    if ((bytes & 31U) == 0U && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL))
    {
        copy_gm_to_ubuf(dst, src, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
        return;
    }
    copy_gm_to_ubuf_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
}

__aicore__ inline void StoreBytes(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if (bytes == 0U)
    {
        return;
    }
    if ((bytes & 31U) == 0U && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL))
    {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b8(dst, src, 0, 1, bytes, 0, 0, 0, 0);
}

__aicore__ inline void CopyGmRange(GM_ADDR dstBase, uint64_t dstByteOff, GM_ADDR srcBase, uint64_t srcByteOff,
                                   uint64_t totalBytes, __ubuf__ uint8_t* buf)
{
    for (uint64_t pos = 0ULL; pos < totalBytes; pos += kDataBufBytes)
    {
        const uint32_t chunk =
            static_cast<uint32_t>((totalBytes - pos < kDataBufBytes) ? (totalBytes - pos) : kDataBufBytes);
        LoadBytes(buf, reinterpret_cast<__gm__ uint8_t*>(srcBase) + srcByteOff + pos, chunk);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        StoreBytes(reinterpret_cast<__gm__ uint8_t*>(dstBase) + dstByteOff + pos, buf, chunk);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void FillMaskRange(GM_ADDR maskBase, uint64_t startRow, uint64_t count, int8_t val,
                                     __ubuf__ uint8_t* buf)
{
    if (count == 0ULL)
    {
        return;
    }
    const uint32_t fillB = static_cast<uint32_t>((count < kDataBufBytes) ? count : kDataBufBytes);
    const uint16_t v16 = (val != 0) ? uint16_t{0x0101} : uint16_t{0x0000};
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(buf), v16, static_cast<uint8_t>((fillB + 255U) >> 8), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    for (uint64_t pos = 0ULL; pos < count; pos += kDataBufBytes)
    {
        const uint32_t chunk = static_cast<uint32_t>((count - pos < kDataBufBytes) ? (count - pos) : kDataBufBytes);
        StoreBytes(reinterpret_cast<__gm__ uint8_t*>(maskBase) + startRow + pos, buf, chunk);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void FillPadRange(GM_ADDR packedBase, uint64_t elemOff, uint64_t countElems, uint32_t isHalf,
                                    uint32_t padBits, __ubuf__ uint8_t* buf)
{
    if (countElems == 0ULL)
    {
        return;
    }
    const uint32_t elemBytes = (isHalf != 0U) ? 2U : 4U;
    const uint64_t totalBytes = countElems * elemBytes;
    const uint32_t fillB = static_cast<uint32_t>((totalBytes < kDataBufBytes) ? totalBytes : kDataBufBytes);
    const uint32_t words32 = (fillB + 3U) >> 2;
    const uint32_t pattern = (isHalf != 0U) ? ((padBits & 0xFFFFU) | ((padBits & 0xFFFFU) << 16)) : padBits;
    __ubuf__ uint32_t* p32 = reinterpret_cast<__ubuf__ uint32_t*>(buf);
    for (uint32_t i = 0U; i < words32; ++i)
    {
        p32[i] = pattern;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    const uint64_t baseByteOff = elemOff * elemBytes;
    for (uint64_t pos = 0ULL; pos < totalBytes; pos += kDataBufBytes)
    {
        const uint32_t chunk =
            static_cast<uint32_t>((totalBytes - pos < kDataBufBytes) ? (totalBytes - pos) : kDataBufBytes);
        StoreBytes(reinterpret_cast<__gm__ uint8_t*>(packedBase) + baseByteOff + pos, buf, chunk);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline uint32_t AlignSlice(uint32_t total, uint32_t core, uint32_t cores, uint32_t gran)
{
    const uint32_t chunks = (gran > 0U) ? ((total + gran - 1U) / gran) : 0U;
    const uint32_t cIdx = (cores > 0U) ? static_cast<uint32_t>((static_cast<uint64_t>(chunks) * core) / cores) : 0U;
    const uint32_t pos = cIdx * gran;
    return (pos < total) ? pos : total;
}

__aicore__ inline void RunEmpty(GM_ADDR inverse, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U || plan.batch == 0U)
    {
        return;
    }
    const uint32_t b0 = AlignSlice(plan.batch, core, cores, 16U);
    const uint32_t b1 = AlignSlice(plan.batch, core + 1U, cores, 16U);
    __ubuf__ int32_t* invUb = reinterpret_cast<__ubuf__ int32_t*>(0U);
    for (uint32_t i = 0U; i < kChunkSeqs; ++i)
    {
        invUb[i] = -1;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    for (uint32_t pos = b0; pos < b1; pos += kChunkSeqs)
    {
        const uint32_t cnt = MinU32(kChunkSeqs, b1 - pos);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(inverse) + pos, invUb, cnt);
    }
}

__aicore__ inline void EmitDenseInverse(GM_ADDR offsets, GM_ADDR inverse, uint32_t b0, uint32_t b1,
                                        __ubuf__ int32_t* offUb, __ubuf__ int32_t* invUb)
{
    for (uint32_t pos = b0; pos < b1; pos += kChunkSeqs)
    {
        const uint32_t cnt = MinU32(kChunkSeqs, b1 - pos);
        LoadI32(offUb, reinterpret_cast<__gm__ int32_t*>(offsets) + pos, cnt + 1U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            const int32_t s0 = offUb[i];
            const int32_t s1 = offUb[i + 1U];
            invUb[i] = (s1 > s0) ? s0 : -1;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(inverse) + pos, invUb, cnt);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void RunDenseSingle(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse,
                                      GM_ADDR caps, const KernelTiling& plan)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    if (cores == 0U)
    {
        return;
    }
    __ubuf__ uint8_t* dataBuf = reinterpret_cast<__ubuf__ uint8_t*>(0U);
    __ubuf__ int32_t* offUb = reinterpret_cast<__ubuf__ int32_t*>(32768U);
    __ubuf__ int32_t* invUb = reinterpret_cast<__ubuf__ int32_t*>(40960U);

    const uint64_t rowBytes = static_cast<uint64_t>(plan.channels) * ((plan.isHalf != 0U) ? 2ULL : 4ULL);
    const uint32_t r0 = AlignSlice(plan.rows, core, cores, 64U);
    const uint32_t r1 = AlignSlice(plan.rows, core + 1U, cores, 64U);
    if (r0 < r1 && rowBytes > 0ULL)
    {
        CopyGmRange(packed, static_cast<uint64_t>(r0) * rowBytes, seqs, static_cast<uint64_t>(r0) * rowBytes,
                    static_cast<uint64_t>(r1 - r0) * rowBytes, dataBuf);
        pipe_barrier(PIPE_ALL);
    }
    if (r0 < r1)
    {
        FillMaskRange(mask, r0, r1 - r0, 1, dataBuf);
    }
    const uint32_t b0 = AlignSlice(plan.batch, core, cores, 16U);
    const uint32_t b1 = AlignSlice(plan.batch, core + 1U, cores, 16U);
    EmitDenseInverse(offsets, inverse, b0, b1, offUb, invUb);
    if (core == 0U)
    {
        invUb[0] = static_cast<int32_t>(plan.rows);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(caps), invUb, 1U);
    }
}

__aicore__ inline int32_t ClassifyBucket(int32_t len, const int32_t bounds[kMaxBuckets], uint32_t buckets)
{
    if (len <= 0)
    {
        return -1;
    }
    for (uint32_t k = 0U; k < buckets; ++k)
    {
        if (len <= bounds[k])
        {
            return static_cast<int32_t>(k);
        }
    }
    return -1;
}

__aicore__ inline void CountBuckets(GM_ADDR offsets, uint32_t batch, const int32_t bounds[kMaxBuckets],
                                    uint32_t buckets, __ubuf__ int32_t* offUb, uint32_t counts[kMaxBuckets])
{
    for (uint32_t k = 0U; k < kMaxBuckets; ++k)
    {
        counts[k] = 0U;
    }
    for (uint32_t pos = 0U; pos < batch; pos += kChunkSeqs)
    {
        const uint32_t cnt = MinU32(kChunkSeqs, batch - pos);
        LoadI32(offUb, reinterpret_cast<__gm__ int32_t*>(offsets) + pos, cnt + 1U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            const int32_t len = offUb[i + 1U] - offUb[i];
            const int32_t bk = ClassifyBucket(len, bounds, buckets);
            if (bk >= 0)
            {
                counts[static_cast<uint32_t>(bk)] += static_cast<uint32_t>(len);
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void CopySequencesAndEmitInverse(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR inverse,
                                                   const int32_t bounds[kMaxBuckets], const uint32_t base[kMaxBuckets],
                                                   uint32_t curRow[kMaxBuckets], __ubuf__ int32_t* offUb,
                                                   __ubuf__ int32_t* invUb, __ubuf__ uint8_t* dataBuf,
                                                   const KernelTiling& plan)
{
    const uint64_t rowBytes = static_cast<uint64_t>(plan.channels) * ((plan.isHalf != 0U) ? 2ULL : 4ULL);
    for (uint32_t pos = 0U; pos < plan.batch; pos += kChunkSeqs)
    {
        const uint32_t cnt = MinU32(kChunkSeqs, plan.batch - pos);
        LoadI32(offUb, reinterpret_cast<__gm__ int32_t*>(offsets) + pos, cnt + 1U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i < cnt; ++i)
        {
            const int32_t s0 = offUb[i];
            const int32_t len = offUb[i + 1U] - s0;
            const int32_t bk = ClassifyBucket(len, bounds, plan.buckets);
            if (bk < 0)
            {
                invUb[i] = -1;
                continue;
            }
            const uint32_t dstRow = base[static_cast<uint32_t>(bk)] + curRow[static_cast<uint32_t>(bk)];
            invUb[i] = static_cast<int32_t>(dstRow);
            curRow[static_cast<uint32_t>(bk)] += static_cast<uint32_t>(len);
            if (rowBytes > 0ULL)
            {
                CopyGmRange(packed, static_cast<uint64_t>(dstRow) * rowBytes, seqs, static_cast<uint64_t>(s0) * rowBytes,
                            static_cast<uint64_t>(len) * rowBytes, dataBuf);
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(inverse) + pos, invUb, cnt);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void ComputeBucketLayout(const uint32_t counts[kMaxBuckets], uint32_t buckets, uint32_t cap,
                                           uint32_t base[kMaxBuckets], uint32_t curRow[kMaxBuckets],
                                           __ubuf__ int32_t* capsUb, GM_ADDR caps)
{
    uint32_t used = 0U;
    for (uint32_t k = 0U; k < buckets; ++k)
    {
        curRow[k] = 0U;
        if (counts[k] > 0U)
        {
            base[k] = used * cap;
            capsUb[used] = static_cast<int32_t>(counts[k]);
            ++used;
        }
        else
        {
            base[k] = 0U;
        }
    }
    if (used > 0U)
    {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        StoreI32(reinterpret_cast<__gm__ int32_t*>(caps), capsUb, used);
    }
}

__aicore__ inline void FillBucketMasksAndPads(GM_ADDR packed, GM_ADDR mask, const uint32_t counts[kMaxBuckets],
                                              const uint32_t base[kMaxBuckets], __ubuf__ uint8_t* dataBuf,
                                              const KernelTiling& plan)
{
    for (uint32_t k = 0U; k < plan.buckets; ++k)
    {
        if (counts[k] == 0U)
        {
            continue;
        }
        const uint64_t bk = base[k];
        FillMaskRange(mask, bk, counts[k], 1, dataBuf);
        if (counts[k] < plan.cap)
        {
            const uint64_t padRows = plan.cap - counts[k];
            FillMaskRange(mask, bk + counts[k], padRows, 0, dataBuf);
            FillPadRange(packed, (bk + counts[k]) * plan.channels, padRows * plan.channels, plan.isHalf, plan.padBits,
                         dataBuf);
        }
    }
}

__aicore__ inline void RunGeneralPack(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR boundaries, GM_ADDR packed, GM_ADDR mask,
                                      GM_ADDR inverse, GM_ADDR caps, const KernelTiling& plan)
{
    __ubuf__ uint8_t* dataBuf = reinterpret_cast<__ubuf__ uint8_t*>(0U);
    __ubuf__ int32_t* offUb = reinterpret_cast<__ubuf__ int32_t*>(32768U);
    __ubuf__ int32_t* invUb = reinterpret_cast<__ubuf__ int32_t*>(40960U);
    __ubuf__ int32_t* bndUb = reinterpret_cast<__ubuf__ int32_t*>(49152U);
    __ubuf__ int32_t* capsUb = reinterpret_cast<__ubuf__ int32_t*>(49408U);

    LoadI32(bndUb, reinterpret_cast<__gm__ int32_t*>(boundaries), plan.buckets);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t bounds[kMaxBuckets];
    for (uint32_t k = 0U; k < kMaxBuckets; ++k)
    {
        bounds[k] = (k < plan.buckets) ? bndUb[k] : 0;
    }

    uint32_t counts[kMaxBuckets];
    CountBuckets(offsets, plan.batch, bounds, plan.buckets, offUb, counts);
    uint32_t base[kMaxBuckets];
    uint32_t curRow[kMaxBuckets];
    ComputeBucketLayout(counts, plan.buckets, plan.cap, base, curRow, capsUb, caps);
    CopySequencesAndEmitInverse(seqs, offsets, packed, inverse, bounds, base, curRow, offUb, invUb, dataBuf, plan);
    pipe_barrier(PIPE_ALL);
    FillBucketMasksAndPads(packed, mask, counts, base, dataBuf, plan);
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void ExecuteBucketPackMask(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR boundaries, GM_ADDR packed,
                                             GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps, const KernelTiling& plan)
{
#ifdef __DAV_C220_VEC__
    if (plan.pathKey == kEmpty)
    {
        RunEmpty(inverse, plan);
        return;
    }
    if (plan.pathKey == kDenseSingle)
    {
        RunDenseSingle(seqs, offsets, packed, mask, inverse, caps, plan);
        return;
    }
    RunGeneralPack(seqs, offsets, boundaries, packed, mask, inverse, caps, plan);
#else
    (void)seqs;
    (void)offsets;
    (void)boundaries;
    (void)packed;
    (void)mask;
    (void)inverse;
    (void)caps;
    (void)plan;
#endif
}

}  // namespace bpm_impl

#ifndef BUCKET_PACK_MASK_OPP

extern "C" __global__ __aicore__ void bucket_pack_mask_kernel(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR boundaries,
                                                              GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse,
                                                              GM_ADDR caps, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const bpm_impl::KernelTiling plan =
        bpm_impl::LoadKernelTiling(reinterpret_cast<const __gm__ bpm_impl::KernelTiling*>(tiling));
    bpm_impl::ExecuteBucketPackMask(seqs, offsets, boundaries, packed, mask, inverse, caps, plan);
}

extern "C" void bucket_pack_mask_kernel_do(uint32_t blockDim, void* stream, const uint8_t* seqs, const uint8_t* offsets,
                                           const uint8_t* boundaries, uint8_t* packed, uint8_t* mask, uint8_t* inverse,
                                           uint8_t* caps, const uint8_t* tiling)
{
    bucket_pack_mask_kernel<<<blockDim, nullptr, stream>>>(
        const_cast<uint8_t*>(seqs), const_cast<uint8_t*>(offsets), const_cast<uint8_t*>(boundaries), packed, mask,
        inverse, caps, const_cast<uint8_t*>(tiling));
}

#endif  // BUCKET_PACK_MASK_OPP
