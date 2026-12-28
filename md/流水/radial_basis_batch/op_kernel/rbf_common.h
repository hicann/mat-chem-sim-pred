/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RBF_COMMON_H_
#define RBF_COMMON_H_

#include <cstdint>
#include "kernel_operator.h"

namespace rbf_interleaved_v53e
{
static constexpr float kG2InvPiF =  2.7804186764e+00f;
static constexpr float kG2MuTF   = -1.6056886648e+00f;
static constexpr float kG2NuTF   =  9.6180928307e-01f;
static constexpr float kS3R0F    = -1.0072437401e+00f;
static constexpr float kS3QuadAF = -1.8654824975e+00f;
static constexpr float kS3QuadBF =  2.6712736957e+00f;

static constexpr float kG2MuBF   = -1.0300764405e+00f;
static constexpr float kG2NuBF   =  3.9582679502e-01f;
static constexpr float kS4A1F    = -1.3639596511e+00f;
static constexpr float kS4B1F    =  4.8716426715e+00f;
static constexpr float kS4A2F    = -1.1997292011e+00f;
static constexpr float kS4B2F    = -2.9026434178e-01f;

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline float KeepF(float x) { return x; }

// Uniformly strided interleaved UB plane array (stride = tileBytes + 256B so even/odd indices alternate banks)
template <uint32_t PLANE_BYTES, uint32_t NUM_PLANES, bool SWAP_PARITY = false>
struct InterleavedPlaneBank {
    __aicore__ __attribute__((always_inline)) static inline __ubuf__ float* Plane(uint32_t idx) {
        return reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(idx * PLANE_BYTES));
    }

    __aicore__ __attribute__((always_inline)) static inline __ubuf__ float* GrpA(uint32_t i) {
        return Plane(SWAP_PARITY ? (2U * i + 1U) : (2U * i));
    }

    __aicore__ __attribute__((always_inline)) static inline __ubuf__ float* GrpB(uint32_t i) {
        return Plane(SWAP_PARITY ? (2U * i) : (2U * i + 1U));
    }

    __aicore__ __attribute__((always_inline)) static inline __ubuf__ float* Channel(uint32_t ch) {
        const uint32_t q = ch >> 2;
        const uint32_t r = ch & 3U;
        if ((q & 1U) == 0U) { return GrpA((q >> 1) * 4U + r); }
        return GrpB((q >> 1) * 4U + r);
    }

    __aicore__ static constexpr uint32_t EndBytes() {
        return NUM_PLANES * PLANE_BYTES;
    }
};

template <typename T>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T* UbAtByte(uint32_t off) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(off));
}

struct WorkSlice {
    uint64_t begin;
    uint64_t count;
};

__aicore__ __attribute__((always_inline)) inline WorkSlice PartitionAligned16(
    uint64_t totalN, uint64_t workerId, uint64_t numWorkers)
{
    if (numWorkers == 0ULL) {
        return WorkSlice{totalN, 0ULL};
    }
    const uint64_t grp16 = (totalN + 15ULL) >> 4;
    const uint64_t lo16  = (grp16 * workerId) / numWorkers;
    const uint64_t hi16  = (grp16 * (workerId + 1ULL)) / numWorkers;
    const uint64_t beg   = lo16 << 4;
    if (lo16 >= hi16 || beg >= totalN) {
        return WorkSlice{totalN, 0ULL};
    }
    const uint64_t rawEnd = hi16 << 4;
    const uint64_t end    = (rawEnd < totalN) ? rawEnd : totalN;
    return WorkSlice{beg, end - beg};
}

struct SingleTileJob {
    uint32_t totalN;
    uint32_t nb;
    uint32_t order;
    uint64_t startE;
    uint32_t curN;
    uint8_t rep;
    bool valid;
};

__aicore__ __attribute__((always_inline)) inline SingleTileJob DecodeSingleTileJob(uint64_t jobDesc) {
    SingleTileJob job{};
    job.totalN = static_cast<uint32_t>(jobDesc & 0xFFFFFFULL);
    const uint32_t tileN = static_cast<uint32_t>((jobDesc >> 24) & 0xFFFFULL);
    job.nb = static_cast<uint32_t>((jobDesc >> 40) & 31ULL);
    job.order = static_cast<uint32_t>(jobDesc >> 45);
    const uint32_t worker = static_cast<uint32_t>(get_block_idx()) * 2U + static_cast<uint32_t>(get_subblockid());
    job.startE = static_cast<uint64_t>(worker) * static_cast<uint64_t>(tileN);
    if (job.startE >= static_cast<uint64_t>(job.totalN)) {
        job.valid = false;
        return job;
    }
    job.curN = (job.startE + tileN <= job.totalN) ? tileN : static_cast<uint32_t>(job.totalN - job.startE);
    job.rep = static_cast<uint8_t>((job.curN + 63U) >> 6);
    job.valid = true;
    return job;
}

__aicore__ __attribute__((always_inline)) inline void InitVecMask() {
    set_mask_norm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

__aicore__ __attribute__((always_inline)) inline void ReadF32(__ubuf__ float* dst, __gm__ float* src, uint32_t n) {
    AscendC::DataCopyGM2UBImpl(dst, src, AscendC::DataCopyParams{1, static_cast<uint16_t>((n + 7U) >> 3), 0, 0});
}

__aicore__ __attribute__((always_inline)) inline void ReadI32(__ubuf__ int32_t* dst, __gm__ int32_t* src, uint32_t n) {
    AscendC::DataCopyGM2UBImpl(dst, src, AscendC::DataCopyParams{1, static_cast<uint16_t>((n + 7U) >> 3), 0, 0});
}

__aicore__ __attribute__((always_inline)) inline void ReadF16(__ubuf__ half* dst, __gm__ half* src, uint32_t n) {
    AscendC::DataCopyGM2UBImpl(dst, src, AscendC::DataCopyParams{1, static_cast<uint16_t>((n + 15U) >> 4), 0, 0});
}

__aicore__ __attribute__((always_inline)) inline void WriteF32(__gm__ float* dst, __ubuf__ float* src, uint32_t n) {
    if ((n & 7U) == 0U) {
        AscendC::DataCopyUB2GMImpl(dst, src, AscendC::DataCopyParams{1, static_cast<uint16_t>(n >> 3), 0, 0});
    } else {
        AscendC::DataCopyPadUB2GMImpl(dst, src, AscendC::DataCopyExtParams{1, n * 4U, 0, 0, 0});
    }
}

__aicore__ __attribute__((always_inline)) inline void WriteF16(__gm__ half* dst, __ubuf__ half* src, uint32_t n) {
    if ((n & 15U) == 0U) {
        AscendC::DataCopyUB2GMImpl(dst, src, AscendC::DataCopyParams{1, static_cast<uint16_t>(n >> 4), 0, 0});
    } else {
        AscendC::DataCopyPadUB2GMImpl(dst, src, AscendC::DataCopyExtParams{1, n * 2U, 0, 0, 0});
    }
}

// Single-instruction 2D strided UB->GM store for cold fallback paths
template <uint32_t ROW_BLOCKS, typename T>
__aicore__ __attribute__((always_inline)) inline void WriteRowsFromAos(
    __gm__ T* dst, __ubuf__ T* aos, uint32_t curN, uint32_t nb)
{
    const uint32_t blockBytes = nb * static_cast<uint32_t>(sizeof(T));
    const uint32_t usedBlocks = (blockBytes + 31U) >> 5;
    const uint32_t srcGap     = (ROW_BLOCKS > usedBlocks) ? (ROW_BLOCKS - usedBlocks) : 0U;
    AscendC::DataCopyPadUB2GMImpl(
        dst, aos, AscendC::DataCopyExtParams{static_cast<uint16_t>(curN), blockBytes, srcGap, 0U, 0U});
}

__aicore__ __attribute__((always_inline)) inline uint32_t BuildKeepWord32(uint32_t nb, uint32_t period) {
    const uint32_t laneMask = (1U << nb) - 1U;
    uint32_t packed = 0U;
    for (uint32_t shift = 0U; shift < 32U; shift += period) {
        packed |= (laneMask << shift);
    }
    return packed;
}

// Direct LocalTensor(TPosition, addr, size) AscendC::GatherMask compaction (direct UB address)
template <typename T, typename MaskT>
__aicore__ __attribute__((always_inline)) inline void CompactViaGatherMask(
    uint32_t dstOff, uint32_t srcOff, uint32_t maskOff,
    uint32_t maxElems, uint16_t repeatTimes)
{
    AscendC::LocalTensor<T>     dstT(AscendC::TPosition::VECCALC, dstOff, maxElems * static_cast<uint32_t>(sizeof(T)));
    AscendC::LocalTensor<T>     srcT(AscendC::TPosition::VECCALC, srcOff, maxElems * static_cast<uint32_t>(sizeof(T)));
    AscendC::LocalTensor<MaskT> maskT(AscendC::TPosition::VECCALC, maskOff, 64U * static_cast<uint32_t>(sizeof(MaskT)));
    uint64_t rsvdCnt = 0ULL;
    AscendC::GatherMaskParams gp{1U, repeatTimes, 8U, 0U};
    AscendC::GatherMask(dstT, srcT, maskT, false, 0U, gp, rsvdCnt);
}

__aicore__ __attribute__((always_inline)) inline uint64_t BroadcastByteMask(uint64_t bits8) {
    const uint64_t sp  = (bits8 * 0x0101010101010101ULL) & 0x8040201008040201ULL;
    const uint64_t msb = (sp + 0x7F7F7F7F7F7F7F7FULL) & 0x8080808080808080ULL;
    return (msb >> 7) * 0xFFULL;
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void SetupTrans8F32(
    uint64_t dstList[16], uint64_t srcList[16], __ubuf__ float* aos)
{
    const uint64_t baseDst = reinterpret_cast<uint64_t>(aos);
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint64_t row = static_cast<uint64_t>(((i & 1U) << 3) | (i >> 1));
        dstList[i] = baseDst + row * 32ULL;
        __ubuf__ float* p = Bank::Channel(i & 7U);
        srcList[i] = reinterpret_cast<uint64_t>(p + ((i >= 8U) ? 8U : 0U));
    }
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void SetupTrans16F32(
    uint64_t dstList[16], uint64_t srcList[16], __ubuf__ float* aos)
{
    const uint64_t baseDst = reinterpret_cast<uint64_t>(aos);
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        dstList[i] = baseDst + static_cast<uint64_t>(i) * 32ULL;
        srcList[i] = reinterpret_cast<uint64_t>(Bank::Channel(i));
    }
}

__aicore__ __attribute__((always_inline)) inline void SetupTrans16F16Split(
    uint64_t dstList[16], uint64_t srcList[16], __ubuf__ half* aos, uint32_t baseA, uint32_t baseB)
{
    const uint64_t baseDst = reinterpret_cast<uint64_t>(aos);
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        dstList[i] = baseDst + static_cast<uint64_t>(i) * 32ULL;
        const bool fromB  = (((i >> 2) & 1U) != 0U);
        const uint32_t sl = ((i >> 3) << 2) | (i & 3U);
        srcList[i] = static_cast<uint64_t>((fromB ? baseB : baseA) + sl * 512U);
    }
}

__aicore__ __attribute__((always_inline)) inline void ExecTrans8F32(
    uint64_t dstList[16], uint64_t srcList[16], uint8_t rep16)
{
    AscendC::TransDataTo5HDParams tp{false, false, rep16,
                                     static_cast<uint16_t>(rep16 > 1U ? 16U : 0U),
                                     static_cast<uint16_t>(rep16 > 1U ? 2U : 0U)};
    AscendC::TransDataTo5HD<float>(dstList, srcList, tp);
}

__aicore__ __attribute__((always_inline)) inline void ExecTrans16F32(
    uint64_t dstList[16], uint64_t srcList[16], uint8_t rep8)
{
    AscendC::TransDataTo5HDParams tp{false, false, rep8,
                                     static_cast<uint16_t>(rep8 > 1U ? 16U : 0U),
                                     static_cast<uint16_t>(rep8 > 1U ? 1U : 0U)};
    AscendC::TransDataTo5HD<float>(dstList, srcList, tp);
}

__aicore__ __attribute__((always_inline)) inline void ExecTrans16F16(
    uint64_t dstList[16], uint64_t srcList[16], uint8_t rep16)
{
    AscendC::TransDataTo5HDParams tp{false, false, rep16,
                                     static_cast<uint16_t>(rep16 > 1U ? 16U : 0U),
                                     static_cast<uint16_t>(rep16 > 1U ? 1U : 0U)};
    AscendC::TransDataTo5HD<half>(dstList, srcList, tp);
}

#endif  // __DAV_C220_VEC__
}  // namespace rbf_interleaved_v53e

#endif  // RBF_COMMON_H_
