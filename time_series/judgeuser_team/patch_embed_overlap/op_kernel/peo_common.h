/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_COMMON_H
#define PEO_COMMON_H

#include <cstdint>
#include "kernel_operator.h"

#if defined(__DAV_CUBE__) || defined(__DAV_C220_CUBE__)
#define PEO_IS_CUBE 1
#else
#define PEO_IS_CUBE 0
#endif

#if defined(__DAV_VEC__) || defined(__DAV_C220_VEC__)
#define PEO_IS_VEC 1
#else
#define PEO_IS_VEC 0
#endif

// Keep active hot MIX side 2048B-aligned (0 x2K crossing) and empty stub 512B-aligned
// so total ELF VMA span stays <= 32 KiB L1 I-Cache with 0 mod32K aliases.
#if PEO_IS_CUBE
#define PEO_MIX_AIC_ATTR  __attribute__((aligned(2048)))
#define PEO_MIX_AIV_2K    __attribute__((aligned(512)))
#define PEO_PADLAST_ATTR  __attribute__((aligned(512)))
#elif PEO_IS_VEC
#define PEO_MIX_AIC_ATTR  __attribute__((aligned(512)))
#define PEO_MIX_AIV_2K    __attribute__((aligned(2048)))
#define PEO_PADLAST_ATTR  __attribute__((aligned(128)))
#else
#define PEO_MIX_AIC_ATTR
#define PEO_MIX_AIV_2K
#define PEO_PADLAST_ATTR
#endif

namespace NsPeo {

constexpr uint32_t kGatherMaxElems = 8192U;
constexpr uint32_t kMaskBufBytes   = 8192U;
constexpr uint32_t kShortPadOffset = 64U;

__aicore__ inline uint32_t GroupFor32B(uint32_t elems)
{
    if ((elems & 7U) == 0U) {
        return 1U;
    }
    if ((elems & 3U) == 0U) {
        return 2U;
    }
    if ((elems & 1U) == 0U) {
        return 4U;
    }
    return 8U;
}

__aicore__ inline void RawLoadU32(uint32_t ubOff, __gm__ uint32_t* srcPtr, uint32_t count)
{
    __ubuf__ void* dst = reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff));
    __gm__ void* src = reinterpret_cast<__gm__ void*>(srcPtr);
    if ((count & 7U) == 0U) {
        copy_gm_to_ubuf(dst, src, 0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1U, count * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawStoreU32(__gm__ uint32_t* dstPtr, uint32_t ubOff, uint32_t count)
{
    __gm__ void* dst = reinterpret_cast<__gm__ void*>(dstPtr);
    __ubuf__ void* src = reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff));
    if ((count & 7U) == 0U) {
        copy_ubuf_to_gm(dst, src, 0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1U, count * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawStoreI8(__gm__ int8_t* dstPtr, uint32_t ubOff, uint32_t bytes)
{
    const uint32_t alnBytes = bytes & ~31U;
    if (alnBytes > 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dstPtr),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff)),
                        0, 1U, static_cast<uint16_t>(alnBytes >> 5U), 0U, 0U);
    }
    const uint32_t rem = bytes & 31U;
    if (rem > 0U) {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dstPtr + alnBytes),
                                 reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff + alnBytes)),
                                 0, 1U, rem, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawVaddsSmall(__ubuf__ int32_t* dst,
                                     __ubuf__ int32_t* src,
                                     int32_t scalar,
                                     uint32_t count)
{
    const uint32_t reps = count >> 6U;
    if (reps > 0U) {
        vadds(dst, src, scalar, static_cast<uint8_t>(reps), 1U, 1U, 8U, 8U);
    }
    const uint32_t rem = count & 63U;
    if (rem > 0U) {
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vadds(dst + (reps << 6U), src + (reps << 6U), scalar, 1U, 1U, 1U, 8U, 8U);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void RawGatherU32(uint32_t dstOff,
                                    uint32_t srcBaseOff,
                                    uint32_t idxOff,
                                    uint32_t validCount)
{
    __ubuf__ uint32_t* dst = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstOff));
    __ubuf__ uint32_t* idx = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(idxOff));
    const uint32_t reps = validCount >> 6U;
    if (reps > 0U) {
        vgather(dst, idx, srcBaseOff, 8U, static_cast<uint8_t>(reps));
    }
    const uint32_t rem = validCount & 63U;
    if (rem > 0U) {
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vgather(dst + (reps << 6U), idx + (reps << 6U), srcBaseOff, 8U, 1U);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline bool ComputeMaskByteRange(
    uint64_t totalMaskBytes, uint32_t idx, uint32_t baseB, uint32_t remB,
    uint64_t& byteStart, uint64_t& byteEnd)
{
    const uint64_t bIdx = static_cast<uint64_t>(idx);
    const uint64_t bStart = bIdx * static_cast<uint64_t>(baseB) +
                            ((idx < remB) ? bIdx : static_cast<uint64_t>(remB));
    const uint64_t bCount = static_cast<uint64_t>(baseB) + ((idx < remB) ? 1ULL : 0ULL);
    byteStart = bStart << 6U;
    if (bCount == 0ULL || byteStart >= totalMaskBytes) {
        return false;
    }
    byteEnd = (bStart + bCount) << 6U;
    if (byteEnd > totalMaskBytes) {
        byteEnd = totalMaskBytes;
    }
    return true;
}

__aicore__ inline void FillMaskBuffer(
    uint32_t ubOff, uint32_t fillBytes, uint32_t maskVal, bool vectorAllowed, event_t evId)
{
    if (!vectorAllowed || fillBytes <= 128U) {
        const uint64_t fill64 = (maskVal != 0U) ? 0x0101010101010101ULL : 0ULL;
        __ubuf__ uint64_t* ubU64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(ubOff));
        const uint32_t qwords = (fillBytes + 7U) >> 3U;
        for (uint32_t i = 0U; i < qwords; ++i) {
            ubU64[i] = fill64;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evId);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evId);
    } else {
        const uint16_t fill16 = (maskVal != 0U) ? 0x0101U : 0x0000U;
        const uint32_t reps = (fillBytes + 255U) >> 8U;
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(ubOff)),
                   fill16, static_cast<uint8_t>(reps), 1U, 1U, 8U, 8U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evId);
    }
}

__aicore__ inline void StoreMaskSliceImpl(
    __gm__ int8_t* gmMaskPtr, uint64_t totalMaskBytes, uint32_t idx,
    uint32_t maskBaseB, uint32_t maskRemB, uint32_t maskVal,
    uint32_t ubOff, bool vectorAllowed, uint32_t maxBufBytes, event_t evId)
{
    uint64_t byteStart = 0ULL;
    uint64_t byteEnd = 0ULL;
    if (!ComputeMaskByteRange(totalMaskBytes, idx, maskBaseB, maskRemB, byteStart, byteEnd)) {
        return;
    }
    const uint64_t coreBytes = byteEnd - byteStart;
    const uint32_t fillBytes = (coreBytes > static_cast<uint64_t>(maxBufBytes))
                                   ? maxBufBytes
                                   : static_cast<uint32_t>(coreBytes);
    FillMaskBuffer(ubOff, fillBytes, maskVal, vectorAllowed, evId);
    uint64_t pos = byteStart;
    while (pos < byteEnd) {
        const uint64_t rem = byteEnd - pos;
        const uint32_t cur = (rem > static_cast<uint64_t>(maxBufBytes))
                                 ? maxBufBytes
                                 : static_cast<uint32_t>(rem);
        RawStoreI8(gmMaskPtr + pos, ubOff, cur);
        pos += static_cast<uint64_t>(cur);
    }
}

__aicore__ inline void StoreGmMaskSliceRaw(
    __gm__ int8_t* gmMaskPtr, uint64_t totalMaskBytes, uint32_t blkIdx,
    uint32_t maskBaseB, uint32_t maskRemB, uint32_t maskVal,
    uint32_t ubOff, bool vectorAllowed)
{
    StoreMaskSliceImpl(gmMaskPtr, totalMaskBytes, blkIdx, maskBaseB, maskRemB,
                       maskVal, ubOff, vectorAllowed, kMaskBufBytes, EVENT_ID3);
}

__aicore__ inline void StoreMaskVecSlice(
    __gm__ int8_t* gmMaskPtr, uint64_t totalMaskBytes, uint32_t coreIdx,
    uint32_t maskBaseB, uint32_t maskRemB, uint32_t ubOff,
    uint32_t maxBufBytes = kMaskBufBytes)
{
    StoreMaskSliceImpl(gmMaskPtr, totalMaskBytes, coreIdx, maskBaseB, maskRemB,
                       1U, ubOff, true, maxBufBytes, EVENT_ID2);
}

__aicore__ inline void ExpandIdxDoubling(
    __ubuf__ int32_t* rawI32, uint32_t initCount, uint32_t totalCount, uint32_t rowElems, uint32_t stepElems)
{
    const uint32_t safeInit = (initCount > 0U) ? initCount : 1U;
    const uint32_t fullCount = (totalCount / safeInit) * safeInit;
    uint32_t built = safeInit;
    while (built < fullCount) {
        const uint32_t rem = fullCount - built;
        const uint32_t add = (rem < built) ? rem : built;
        RawVaddsSmall(rawI32 + built * rowElems, rawI32,
                      static_cast<int32_t>((built * stepElems) << 2U), add * rowElems);
        AscendC::PipeBarrier<PIPE_V>();
        built += add;
    }
    if (fullCount < totalCount) {
        const uint32_t tail = totalCount - fullCount;
        const uint32_t tailAln8 = ((tail * rowElems) + 7U) & ~7U;
        RawVaddsSmall(rawI32 + fullCount * rowElems, rawI32,
                      static_cast<int32_t>((fullCount * stepElems) << 2U), tailAln8);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BuildSubRowIdxCompact(uint32_t ubIdxOff, uint32_t maxSubP, uint32_t D, uint32_t S)
{
    __ubuf__ uint32_t* rawU32 = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(ubIdxOff));
    __ubuf__ int32_t* rawI32 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(ubIdxOff));
    const uint32_t gP = GroupFor32B(D);
    const uint32_t initP = (maxSubP < gP) ? maxSubP : gP;
    for (uint32_t p = 0U; p < initP; ++p) {
        const uint32_t base = p * S;
        const uint32_t dstOff = p * D;
        for (uint32_t d = 0U; d < D; ++d) {
            rawU32[dstOff + d] = (base + d) << 2U;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    if (maxSubP > initP) {
        ExpandIdxDoubling(rawI32, initP, maxSubP, D, S);
    }
}

__aicore__ inline void BuildBatchIdxCompact(
    uint32_t ubIdxOff, uint32_t batchM, uint32_t L, uint32_t P, uint32_t D, uint32_t S)
{
    const uint32_t PD = P * D;
    __ubuf__ int32_t* rawI32 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(ubIdxOff));
    __ubuf__ uint32_t* rawU32 = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(ubIdxOff));
    const uint32_t gM = GroupFor32B(PD);
    const uint32_t initM = (batchM < gM) ? batchM : gM;
    for (uint32_t r = 0U; r < initM; ++r) {
        const uint32_t rIn = r * L;
        const uint32_t rOut = r * PD;
        for (uint32_t p = 0U; p < P; ++p) {
            const uint32_t sBase = rIn + p * S;
            const uint32_t dBase = rOut + p * D;
            for (uint32_t d = 0U; d < D; ++d) {
                rawU32[dBase + d] = (sBase + d) << 2U;
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    if (batchM > gM) {
        ExpandIdxDoubling(rawI32, gM, batchM, PD, L);
    }
}

#pragma begin_pipe(V)
__aicore__ inline void ExpandHalfOvlpBatchedPipeV(
    AscendC::LocalTensor<uint32_t>& out,
    AscendC::LocalTensor<uint32_t>& in,
    uint8_t repR,
    uint32_t fullG,
    uint32_t remP,
    uint16_t pdBlk16,
    uint16_t lBlk16,
    uint32_t sBlk)
{
    const uint32_t dBlk = sBlk << 1U;
    const AscendC::CopyRepeatParams rpInterleave(
        static_cast<uint8_t>(dBlk), static_cast<uint8_t>(sBlk), pdBlk16, lBlk16);
    for (uint32_t g = 0U; g < fullG; ++g) {
        const uint32_t outG = (g << 3U) * dBlk;
        const uint32_t inG  = (g << 3U) * sBlk;
        for (uint32_t b = 0U; b < dBlk; ++b) {
            AscendC::Copy<uint32_t, false>(out[(outG + b) << 3U], in[(inG + b) << 3U], 64U, repR, rpInterleave);
        }
    }
    if (remP == 1U && dBlk <= 8U) {
        const uint32_t pBase = fullG << 3U;
        const uint32_t elems = dBlk << 3U;
        set_vector_mask(0ULL, (elems == 64U) ? ~0ULL : ((1ULL << elems) - 1ULL));
        AscendC::Copy<uint32_t, false>(out[(pBase * dBlk) << 3U], in[(pBase * sBlk) << 3U],
                                       static_cast<uint64_t>(elems), repR,
                                       AscendC::CopyRepeatParams(1U, 1U, pdBlk16, lBlk16));
        set_vector_mask(~0ULL, ~0ULL);
    } else if (remP > 0U) {
        const uint32_t pBase = fullG << 3U;
        const uint32_t elems = remP << 3U;
        set_vector_mask(0ULL, (1ULL << elems) - 1ULL);
        for (uint32_t b = 0U; b < dBlk; ++b) {
            AscendC::Copy<uint32_t, false>(out[(pBase * dBlk + b) << 3U], in[(pBase * sBlk + b) << 3U],
                                           static_cast<uint64_t>(elems), repR, rpInterleave);
        }
        set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void ExpandHalfOvlp1RowPipeV(
    __ubuf__ int32_t* ubOut,
    __ubuf__ int32_t* ubIn,
    uint8_t rep8,
    uint8_t sBlk)
{
    if (sBlk == 2U) {
        vadds(ubOut,       ubIn,       0, rep8, 4U, 2U, 32U, 16U);
        vadds(ubOut + 8U,  ubIn + 8U,  0, rep8, 4U, 2U, 32U, 16U);
        vadds(ubOut + 16U, ubIn + 16U, 0, rep8, 4U, 2U, 32U, 16U);
        vadds(ubOut + 24U, ubIn + 24U, 0, rep8, 4U, 2U, 32U, 16U);
    } else {
        const uint8_t dBlk = static_cast<uint8_t>(sBlk << 1U);
        const uint8_t sRep = static_cast<uint8_t>(sBlk << 3U);
        const uint8_t dRep = static_cast<uint8_t>(dBlk << 3U);
        const uint32_t dElems = static_cast<uint32_t>(dBlk) << 3U;
        #pragma unroll 1
        for (uint32_t k = 0U; k < dElems; k += 8U) {
            vadds(ubOut + k, ubIn + k, 0, rep8, dBlk, sBlk, dRep, sRep);
        }
    }
}
#pragma end_pipe

struct alignas(64) HalfOvlp1RowParams {
    uint64_t x;
    uint64_t z;
    uint64_t pad_mask;
    uint64_t pack0;
    uint64_t pack1;
    uint64_t pad0;
    uint64_t pad1;
    uint64_t pad2;
};

struct HalfOvlp1RowSlot {
    HalfOvlp1RowParams p;
    uint8_t gap[448];
};

struct HalfOvlp1RowPacket3 {
    HalfOvlp1RowSlot s0;
    HalfOvlp1RowSlot s1;
    HalfOvlp1RowParams s2;
};

struct alignas(64) Vnchw16Params {
    uint64_t x;
    uint64_t z;
    uint64_t pad_mask;
    uint64_t pack0;
    uint64_t pack1;
    uint64_t pack2;
    uint64_t pad0;
    uint64_t pad1;
};

struct Vnchw16Slot {
    Vnchw16Params p;
    uint8_t gap[448];
};

struct Vnchw16Packet3 {
    Vnchw16Slot s0;
    Vnchw16Slot s1;
    Vnchw16Params s2;
};

}  // namespace NsPeo

#if PEO_IS_CUBE
template <uint32_t K, uint32_t N>
struct PeoZnTable {
    float data[K * N];
};

struct PeoOvlp16Bank {
    PeoZnTable<16U, 16U> entry[28U];
};

static constexpr PeoOvlp16Bank MakeOvlp16Bank()
{
    PeoOvlp16Bank bank{};
    uint32_t slot = 0U;
    for (uint32_t d = 2U; d <= 8U; ++d) {
        for (uint32_t s = 1U; s < d; ++s) {
            const uint32_t maxPByN = 16U / d;
            const uint32_t maxPByK = (16U - d) / s + 1U;
            const uint32_t maxP = (maxPByN < maxPByK) ? maxPByN : maxPByK;
            for (uint32_t p = 0U; p < maxP; ++p) {
                for (uint32_t j = 0U; j < d; ++j) {
                    const uint32_t k = p * s + j;
                    const uint32_t n = p * d + j;
                    const uint32_t kb = k >> 3U;
                    const uint32_t idx = kb * 128U + n * 8U + (k & 7U);
                    bank.entry[slot].data[idx] = 1.0f;
                }
            }
            ++slot;
        }
    }
    return bank;
}

__gm__ __attribute__((aligned(64))) static const PeoOvlp16Bank kPeoOvlp16Zn = MakeOvlp16Bank();
#endif

#endif  // PEO_COMMON_H
