/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "qsc_scalar_cold.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

constexpr uint8_t VSEL_TENSOR = static_cast<uint8_t>(SELMODE::VSEL_TENSOR_TENSOR_MODE);
constexpr float SENTINEL_POS = 1.0e30f;
constexpr float SENTINEL_NEG = -1.0e30f;
constexpr float BOUND_VDIV_SYM = 0.49997f;
constexpr float BOUND_VDIV_ASYM = 0.49995f;
constexpr float BOUND_VMUL_SYM = 0.499983f;
constexpr float BOUND_VMUL_VDIV_SYM = 0.49994f;
constexpr float BOUND_VMUL_ASYM = 0.49990f;
constexpr float TINY_THRESH = 1.0e-28f;
constexpr float PRE_MUL_F32 = 1.2676506002282294e30f;
constexpr float PRE_INV_F32 = 7.888609052210118e-31f;

template <uint32_t OFF> QSC_INLINE __ubuf__ float* UbF32() { return reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ int32_t* UbI32() { return reinterpret_cast<__ubuf__ int32_t*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ uint32_t* UbU32() { return reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ uint64_t* UbU64() { return reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ half* UbF16() { return reinterpret_cast<__ubuf__ half*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ int8_t* UbI8() { return reinterpret_cast<__ubuf__ int8_t*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ uint8_t* UbU8() { return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(OFF)); }
template <uint32_t OFF> QSC_INLINE __ubuf__ uint16_t* UbU16() { return reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(OFF)); }

QSC_INLINE __ubuf__ float* UbF32Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ int32_t* UbI32Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ int32_t*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ uint32_t* UbU32Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ uint64_t* UbU64Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ uint16_t* UbU16Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ uint8_t* UbU8Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ int8_t* UbI8Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ int8_t*>(static_cast<uint64_t>(off)); }
QSC_INLINE __ubuf__ half* UbF16Dyn(uint32_t off) { return reinterpret_cast<__ubuf__ half*>(static_cast<uint64_t>(off)); }

QSC_INLINE uint32_t Ctz64Fast(uint64_t w)
{
    uint64_t lsb = w & (0ULL - w);
    return static_cast<uint32_t>(63 - clz(lsb));
}

QSC_INLINE void SetFullMask() { set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); }
QSC_INLINE void SetFullMaskFast() { set_vector_mask(~0ULL, ~0ULL); }

QSC_INLINE void SetF32TailMask(uint32_t n)
{
    uint64_t m = (n >= 64U) ? ~0ULL : ((1ULL << n) - 1ULL);
    set_vector_mask(0ULL, m);
}

QSC_INLINE void SetCmpMaskAddr(uint32_t cmpSlotOff, uint32_t maskOff)
{
    vector_dup(UbU32Dyn(cmpSlotOff), maskOff, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32Dyn(cmpSlotOff));
    pipe_barrier(PIPE_V);
}

QSC_INLINE void LoadAlignF32(uint32_t dstOff, __gm__ const float* src, uint32_t count)
{
    copy_gm_to_ubuf_align_b32(UbF32Dyn(dstOff), const_cast<__gm__ float*>(src),
                              0, 1, count << 2, 0, 0, 0, 0);
}

QSC_INLINE void StoreAlignB32(__gm__ void* dst, uint32_t srcOff, uint32_t count)
{
    copy_ubuf_to_gm_align_b32(dst, reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(srcOff)),
                              0, 1, count << 2, 0, 0, 0, 0);
}

QSC_INLINE void StoreAlignI8(__gm__ int8_t* dst, uint32_t srcOff, uint32_t count)
{
    copy_ubuf_to_gm_align_b8(dst, UbI8Dyn(srcOff), 0, 1, count, 0, 0, 0, 0);
}

template <bool FastMask>
QSC_INLINE void Broadcast16Or32To64Impl(uint32_t dstOff, uint32_t srcOff, uint32_t C)
{
    if (C == 16U) {
        set_vector_mask(0x0000FFFF0000FFFFULL, 0x0000FFFF0000FFFFULL);
        vor(UbU16Dyn(dstOff), UbU16Dyn(srcOff), UbU16Dyn(srcOff), 1, 1, 0, 0, 8, 0, 0);
        set_vector_mask(0xFFFF0000FFFF0000ULL, 0xFFFF0000FFFF0000ULL);
        vor(UbU16Dyn(dstOff), UbU16Dyn(srcOff + 32U), UbU16Dyn(srcOff + 32U), 1, 1, 0, 0, 8, 0, 0);
    } else {
        set_vector_mask(0ULL, ~0ULL);
        vor(UbU16Dyn(dstOff), UbU16Dyn(srcOff), UbU16Dyn(srcOff), 1, 1, 1, 1, 8, 8, 8);
        vor(UbU16Dyn(dstOff + 128U), UbU16Dyn(srcOff), UbU16Dyn(srcOff), 1, 1, 1, 1, 8, 8, 8);
    }
    if constexpr (FastMask) {
        SetFullMaskFast();
    } else {
        SetFullMask();
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE void Broadcast16Or32To64Fast(uint32_t dstOff, uint32_t srcOff, uint32_t C)
{
    Broadcast16Or32To64Impl<true>(dstOff, srcOff, C);
}

QSC_INLINE void Broadcast16Or32To64(uint32_t dstOff, uint32_t srcOff, uint32_t C)
{
    Broadcast16Or32To64Impl<false>(dstOff, srcOff, C);
}

QSC_INLINE void QscWritePack4Or2(__ubuf__ uint64_t* pk, uint32_t C, uint64_t loPair, uint64_t hiPair)
{
    pk[0] = loPair;
    pk[1] = (C == 4U) ? hiPair : loPair;
    pk[2] = loPair;
    pk[3] = (C == 4U) ? hiPair : loPair;
}

QSC_INLINE void PrepareSmallCTablesScalar(uint32_t f4Off, uint32_t f2Off, uint32_t packOff, uint32_t C)
{
    __ubuf__ uint64_t* f4 = UbU64Dyn(f4Off);
    f4[0] = 0x0000001400000010ULL;
    f4[1] = 0x0000001C00000018ULL;
    if (C != 4U) {
        UbU64Dyn(f2Off)[0] = 0x0000000C00000008ULL;
    }
    QscWritePack4Or2(UbU64Dyn(packOff), C, 0x0000000400000000ULL, 0x0000000C00000008ULL);
    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
}

QSC_INLINE void PreparePackOnlyScalar(uint32_t packOff, uint32_t C)
{
    QscWritePack4Or2(UbU64Dyn(packOff), C, 0x0000000400000000ULL, 0x0000000C00000008ULL);
    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
}

QSC_INLINE void PrepareVcGatherPackAsync(uint32_t packOff, uint32_t C)
{
    QscWritePack4Or2(UbU64Dyn(packOff), C, 0x0000002000000000ULL, 0x0000006000000040ULL);
    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
}

QSC_INLINE void PrepareTinyPackedOffsets(uint32_t off, uint32_t channels)
{
    const uint64_t pattern = (channels == 1U) ? ~0ULL :
        ((channels == 2U) ? 0x5555555555555555ULL : 0x1111111111111111ULL);
    for (uint32_t c = 0U; c < channels; ++c) {
        set_vector_mask(0ULL, pattern << c);
        vector_dup(UbU32Dyn(off), c * 4U, 1, 1, 1, 8, 0);
    }
    SetFullMask();
}

QSC_INLINE void CopyGmToUbContigF32(uint32_t dstOff, __gm__ const float* src, uint32_t count)
{
    uint32_t bytes = count << 2;
    uint64_t addr = reinterpret_cast<uint64_t>(src);
    if (((addr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(dstOff)),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(src)),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbF32Dyn(dstOff), const_cast<__gm__ float*>(src),
                                  0, 1, bytes, 0, 0, 0, 0);
    }
}

QSC_INLINE void CopyUbToGmContigB32(__gm__ void* dst, uint32_t srcOff, uint32_t count)
{
    uint32_t bytes = count << 2;
    uint64_t addr = reinterpret_cast<uint64_t>(dst);
    if (((addr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(srcOff)),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(srcOff)),
                                  0, 1, bytes, 0, 0, 0, 0);
    }
}

QSC_INLINE void CopyUbToGmContigI8(__gm__ int8_t* dst, uint32_t srcOff, uint32_t count)
{
    uint64_t addr = reinterpret_cast<uint64_t>(dst);
    if (((addr | static_cast<uint64_t>(count)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(srcOff)),
                        0, 1, static_cast<uint16_t>(count >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(dst, UbI8Dyn(srcOff), 0, 1, count, 0, 0, 0, 0);
    }
}

template <uint32_t Pitch>
QSC_INLINE void LoadRowsPitch(
    uint32_t dstOff, __gm__ const float* srcBase, uint32_t nr, uint32_t width, uint32_t channels)
{
    constexpr uint32_t pitchBytes = Pitch << 2;
    constexpr uint32_t pitchBlks = Pitch >> 3;
    uint32_t wBytes = width << 2;
    uint32_t cBytes = channels << 2;
    uint64_t sAddr = reinterpret_cast<uint64_t>(srcBase);
    if (((sAddr | static_cast<uint64_t>(wBytes) | static_cast<uint64_t>(cBytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(dstOff)),
                        const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(srcBase)),
                        0, static_cast<uint16_t>(nr), static_cast<uint16_t>(wBytes >> 5),
                        static_cast<uint16_t>((cBytes - wBytes) >> 5),
                        static_cast<uint16_t>((pitchBytes - wBytes) >> 5));
    } else {
        uint32_t alignedBlocks = (wBytes + 31U) >> 5;
        copy_gm_to_ubuf_align_b32(UbF32Dyn(dstOff), const_cast<__gm__ float*>(srcBase),
                                  0, static_cast<uint16_t>(nr), wBytes, 0, 0,
                                  cBytes - wBytes, pitchBlks - alignedBlocks);
    }
}

template <uint32_t Pitch>
QSC_INLINE void StoreRowsPitchI8(
    __gm__ int8_t* dstBase, uint32_t srcOff, uint32_t nr, uint32_t width, uint32_t channels)
{
    constexpr uint32_t pitchBlks = Pitch >> 5;
    uint64_t dAddr = reinterpret_cast<uint64_t>(dstBase);
    if (((dAddr | static_cast<uint64_t>(width) | static_cast<uint64_t>(channels)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dstBase),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(srcOff)),
                        0, static_cast<uint16_t>(nr), static_cast<uint16_t>(width >> 5),
                        static_cast<uint16_t>((Pitch - width) >> 5),
                        static_cast<uint16_t>((channels - width) >> 5));
    } else {
        uint32_t srcGapBlk = pitchBlks - ((width + 31U) >> 5);
        copy_ubuf_to_gm_align_b8(dstBase, UbI8Dyn(srcOff), 0, static_cast<uint16_t>(nr), width,
                                 0, 0, srcGapBlk, channels - width);
    }
}

QSC_INLINE void LoadRowsPitch64(uint32_t d, __gm__ const float* s, uint32_t nr, uint32_t w, uint32_t c)
{
    LoadRowsPitch<64U>(d, s, nr, w, c);
}

QSC_INLINE void LoadRowsPitch128(uint32_t d, __gm__ const float* s, uint32_t nr, uint32_t w, uint32_t c)
{
    LoadRowsPitch<128U>(d, s, nr, w, c);
}

QSC_INLINE void StoreRowsPitch64_I8(__gm__ int8_t* d, uint32_t s, uint32_t nr, uint32_t w, uint32_t c)
{
    StoreRowsPitchI8<64U>(d, s, nr, w, c);
}

QSC_INLINE void StoreRowsPitch128_I8(__gm__ int8_t* d, uint32_t s, uint32_t nr, uint32_t w, uint32_t c)
{
    StoreRowsPitchI8<128U>(d, s, nr, w, c);
}

QSC_INLINE void LoadRows256M(uint32_t ubOff, const __gm__ float* src, uint32_t nr, uint32_t C)
{
    if (nr == 0U) {
        return;
    }
    uint32_t s = (C - 256U) >> 3;
    if (s <= 65535U) {
        copy_gm_to_ubuf(UbF32Dyn(ubOff), src, 0, static_cast<uint16_t>(nr), 32, static_cast<uint16_t>(s), 0);
    } else {
        for (uint32_t r = 0U; r < nr; ++r) {
            copy_gm_to_ubuf(UbF32Dyn(ubOff + (r << 10)), src + static_cast<uint64_t>(r) * C, 0, 1, 32, 0, 0);
        }
    }
}

QSC_INLINE void StoreRows256I8M(__gm__ int8_t* dst, uint32_t ubOff, uint32_t nr, uint32_t C)
{
    if (nr == 0U) {
        return;
    }
    uint32_t s = (C - 256U) >> 5;
    if (s <= 65535U) {
        copy_ubuf_to_gm(dst, UbI8Dyn(ubOff), 0, static_cast<uint16_t>(nr), 8, 0, static_cast<uint16_t>(s));
    } else {
        for (uint32_t r = 0U; r < nr; ++r) {
            copy_ubuf_to_gm(dst + static_cast<uint64_t>(r) * C, UbI8Dyn(ubOff + (r << 8)), 0, 1, 8, 0, 0);
        }
    }
}

QSC_INLINE void ReplicateVecPow2(uint32_t bufOff, uint32_t C)
{
    if (C == 8U) {
        set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
        vadds(UbF32Dyn(bufOff + 32U), UbF32Dyn(bufOff), 0.0f, 1, 1, 0, 8, 0);
        SetFullMask();
        pipe_barrier(PIPE_V);
        return;
    }
    if (C <= 16U) {
        SetF32TailMask(16U);
        vadds(UbF32Dyn(bufOff + 64U), UbF32Dyn(bufOff), 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (C <= 32U) {
        SetF32TailMask(32U);
        vadds(UbF32Dyn(bufOff + 128U), UbF32Dyn(bufOff), 0.0f, 1, 1, 1, 8, 8);
        SetFullMask();
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void ReplicateAnyPow2InV(
    uint32_t bufOff, uint32_t tmp0Off, uint32_t tmp1Off, uint32_t tmp2Off,
    uint32_t maskOff, uint32_t cmpSlotOff, uint32_t C)
{
    if (C == 64U) {
        return;
    }
    if (C >= 8U) {
        ReplicateVecPow2(bufOff, C);
        return;
    }
    vbrcb(UbU32Dyn(tmp0Off), UbU32Dyn(bufOff), 1, 8, 1);
    if (C == 1U) {
        pipe_barrier(PIPE_V);
        vadds(UbF32Dyn(bufOff), UbF32Dyn(tmp0Off), 0.0f, 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);
        return;
    }
    vector_dup(UbU32Dyn(maskOff), 0x55555555U, 1, 1, 1, 8, 0);
    SetCmpMaskAddr(cmpSlotOff, maskOff);
    SetF32TailMask(8U);
    vsel(UbF32Dyn(tmp1Off), UbF32Dyn(tmp0Off), UbF32Dyn(tmp0Off + 32U), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    if (C == 2U) {
        SetFullMask();
        pipe_barrier(PIPE_V);
        vadds(UbF32Dyn(bufOff), UbF32Dyn(tmp1Off), 0.0f, 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);
        return;
    }
    vsel(UbF32Dyn(tmp2Off), UbF32Dyn(tmp0Off + 64U), UbF32Dyn(tmp0Off + 96U), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    SetFullMask();
    vector_dup(UbU32Dyn(maskOff), 0x33333333U, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    SetF32TailMask(8U);
    vsel(UbF32Dyn(tmp0Off), UbF32Dyn(tmp1Off), UbF32Dyn(tmp2Off), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    SetFullMask();
    pipe_barrier(PIPE_V);
    vadds(UbF32Dyn(bufOff), UbF32Dyn(tmp0Off), 0.0f, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void ReplicateGe8Batch(uint32_t baseOff, uint32_t C, uint8_t nVecs)
{
    if (C == 64U) {
        return;
    }
    if (C == 8U) {
        set_vector_mask(0x0000FFFFFFFFFFFFULL, ~0ULL);
        vor(UbU16Dyn(baseOff + 32U), UbU16Dyn(baseOff), UbU16Dyn(baseOff), nVecs, 1, 0, 0, 8, 8, 8);
        SetFullMask();
        pipe_barrier(PIPE_V);
        return;
    }
    if (C == 16U) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(UbU16Dyn(baseOff + 64U), UbU16Dyn(baseOff), UbU16Dyn(baseOff), nVecs, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, ~0ULL);
    vor(UbU16Dyn(baseOff + 128U), UbU16Dyn(baseOff), UbU16Dyn(baseOff), nVecs, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
}

}  // namespace QuantV4
#endif
