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

namespace neighbor_v5 {
using namespace AscendC;

static constexpr uint32_t MAX_UB_BYTES = 196352u;
static constexpr int32_t TIER1_MAX_N = 1024;
static constexpr int32_t MAX_T2_CORES = 48;
static constexpr int32_t MAX_CELLS = 32768;
static constexpr uint32_t UB_REAL_RL = 0x0040u;
static constexpr uint32_t UB_REAL_RI = 0x0088u;
static constexpr uint32_t UB_REAL_RC2 = 0x00D0u;
static constexpr uint32_t UB_M_SHIFT1 = 0x00E0u;
static constexpr uint32_t UB_EXP_MASK = 0x0100u;
static constexpr uint8_t VSEL_MODE_TENSOR = static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE);

__aicore__ __attribute__((always_inline)) inline void ResetMaskAll()
{
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

__aicore__ __attribute__((always_inline)) inline float AbsF(float x)
{
    return x < 0.0f ? -x : x;
}

__aicore__ __attribute__((always_inline)) inline float PosInfF()
{
    union { uint32_t u; float f; } v;
    v.u = 0x7f800000u;
    return v.f;
}

__aicore__ __attribute__((always_inline)) inline float NegInfF()
{
    union { uint32_t u; float f; } v;
    v.u = 0xff800000u;
    return v.f;
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ float* UbF32(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ float*>(0) + (byteOff >> 2);
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ int32_t* UbI32(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ int32_t*>(0) + (byteOff >> 2);
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ uint32_t* UbU32(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint32_t*>(0) + (byteOff >> 2);
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ uint16_t* UbU16(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(0) + (byteOff >> 1);
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ uint8_t* UbU8(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint8_t*>(0) + byteOff;
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ uint64_t* UbU64(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint64_t*>(0) + (byteOff >> 3);
}

__aicore__ __attribute__((always_inline)) inline int32_t FastPop64(uint64_t x)
{
#ifdef ASCENDC_CPU_DEBUG
    return __builtin_popcountll(x);
#else
    return static_cast<int32_t>(bcnt1(x));
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t FastPop32(uint32_t x)
{
#ifdef ASCENDC_CPU_DEBUG
    return __builtin_popcount(x);
#else
    return static_cast<int32_t>(bcnt1(static_cast<uint64_t>(x)));
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t FastCtz64(uint64_t x)
{
#ifdef ASCENDC_CPU_DEBUG
    return __builtin_ctzll(x);
#else
    uint64_t lsb = x & (0ULL - x);
    return 63 - static_cast<int32_t>(clz(lsb));
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t FastCtz32(uint32_t x)
{
#ifdef ASCENDC_CPU_DEBUG
    return __builtin_ctz(x);
#else
    return FastCtz64(static_cast<uint64_t>(x));
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t FastMsb64(uint64_t x)
{
#ifdef ASCENDC_CPU_DEBUG
    return 63 - __builtin_clzll(x);
#else
    return 63 - static_cast<int32_t>(clz(x));
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t FastMsb32(uint32_t x)
{
#ifdef ASCENDC_CPU_DEBUG
    return 31 - __builtin_clz(x);
#else
    return 63 - static_cast<int32_t>(clz(static_cast<uint64_t>(x)));
#endif
}

__aicore__ __attribute__((always_inline)) inline int32_t PrefixOnes64(uint64_t w)
{
    return (w == 0xFFFFFFFFFFFFFFFFULL) ? 64 : FastCtz64(~w);
}

__aicore__ __attribute__((always_inline)) inline void CopyGmToUbBytes(
    GM_ADDR gmBase, int64_t byteOffset, uint32_t ubByteOff, uint32_t bytes)
{
    if (bytes == 0u) return;
    __gm__ uint8_t* srcPtr = reinterpret_cast<__gm__ uint8_t*>(gmBase) + byteOffset;
    uint32_t alignCheck = bytes | static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcPtr));
    if ((alignCheck & 31u) == 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(ubByteOff),
                        reinterpret_cast<__gm__ void*>(srcPtr),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbF32(ubByteOff),
                                  reinterpret_cast<__gm__ float*>(srcPtr),
                                  0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void CopyUbToGmBytes(
    GM_ADDR gmBase, int64_t byteOffset, uint32_t ubByteOff, uint32_t bytes)
{
    if (bytes == 0u) return;
    __gm__ uint8_t* dstPtr = reinterpret_cast<__gm__ uint8_t*>(gmBase) + byteOffset;
    uint32_t alignCheck = bytes | static_cast<uint32_t>(reinterpret_cast<uint64_t>(dstPtr));
    if ((alignCheck & 31u) == 0u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dstPtr),
                        reinterpret_cast<__ubuf__ void*>(ubByteOff),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(dstPtr),
                                  UbI32(ubByteOff),
                                  0, 1, bytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void InitCommonUbTables()
{
    __ubuf__ uint64_t* ms = UbU64(UB_M_SHIFT1);
    ms[0] = 0xFFFFFFFFFFFFFFFEULL;
    ms[1] = 0xFFFFFFFFFFFFFFFFULL;
    ms[2] = 0xFFFFFFFFFFFFFFFFULL;
    ms[3] = 0xFFFFFFFFFFFFFFFFULL;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(UB_EXP_MASK), 0x7f800000, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

struct Wide {
    float h;
    float l;
};

__aicore__ __attribute__((always_inline)) inline Wide W(float x)
{
    return {x, 0.0f};
}

__aicore__ __attribute__((always_inline)) inline Wide AddW(Wide a, Wide b)
{
    float s = a.h + b.h;
    float v = s - a.h;
    float t = ((b.h - v) + (a.h - (s - v))) + a.l + b.l;
    float h = s + t;
    return {h, t - (h - s)};
}

__aicore__ __attribute__((always_inline)) inline Wide NegW(Wide a)
{
    return {-a.h, -a.l};
}

__aicore__ __attribute__((always_inline)) inline Wide SubW(Wide a, Wide b)
{
    return AddW(a, NegW(b));
}

__aicore__ __attribute__((always_inline)) inline Wide MulW(Wide a, Wide b)
{
    float ca = 4097.0f * a.h;
    float cb = 4097.0f * b.h;
    float ah = ca - (ca - a.h);
    float bh = cb - (cb - b.h);
    float al = a.h - ah;
    float bl = b.h - bh;
    float p = a.h * b.h;
    float e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    e = e + a.h * b.l + a.l * b.h;
    float h = p + e;
    return {h, e - (h - p)};
}

__aicore__ __attribute__((always_inline)) inline Wide DivW(Wide a, Wide b)
{
    float q = a.h / b.h;
    Wide r = SubW(a, MulW(b, W(q)));
    return AddW(W(q), W((r.h + r.l) / b.h));
}

}  // namespace neighbor_v5
