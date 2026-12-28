/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_SORT_UTILS_H_
#define COALESCE_SORT_UTILS_H_

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"

namespace g71c
{

__aicore__ static constexpr uint64_t MRG_CFG(uint8_t rep, uint8_t vbit)
{
    return static_cast<uint64_t>(rep) | (static_cast<uint64_t>(vbit) << 8);
}

__aicore__ static constexpr uint64_t MRG_LEN(uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3)
{
    return static_cast<uint64_t>(l0) | (static_cast<uint64_t>(l1) << 16) |
           (static_cast<uint64_t>(l2) << 32) | (static_cast<uint64_t>(l3) << 48);
}

template <typename T>
__aicore__ inline __ubuf__ T* ub(uint64_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(byteOff);
}

union U32F32
{
    uint32_t u;
    float f;
};

__aicore__ inline int32_t meta_K(uint64_t m) { return static_cast<int32_t>(m & 0xFFFULL); }
__aicore__ inline int32_t meta_Kp(uint64_t m) { return static_cast<int32_t>((m >> 12) & 0xFFFULL); }
__aicore__ inline int32_t meta_nodes(uint64_t m) { return static_cast<int32_t>((m >> 34) & 0x3FFFFFFFULL); }
__aicore__ inline int32_t u8_K(uint64_t w) { return static_cast<int32_t>(w & 0x3FFULL); }
__aicore__ inline int32_t u8_nodes(uint64_t w) { return static_cast<int32_t>((w >> 10) & 0x3FFFFFULL); }
__aicore__ inline float u8_nhi(uint64_t w)
{
    U32F32 x;
    x.u = static_cast<uint32_t>(w >> 32);
    return x.f;
}

__aicore__ inline int32_t safe_div_i32(int32_t num, int32_t den)
{
    if (den == 0)
    {
        return 0;
    }
    return num / den;
}

__aicore__ inline void init_iota_seed16(__ubuf__ uint32_t* idx0)
{
    __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(idx0);
    p64[0] = 0x0000000100000000ULL;
    p64[1] = 0x0000000300000002ULL;
    p64[2] = 0x0000000500000004ULL;
    p64[3] = 0x0000000700000006ULL;
    p64[4] = 0x0000000900000008ULL;
    p64[5] = 0x0000000B0000000AULL;
    p64[6] = 0x0000000D0000000CULL;
    p64[7] = 0x0000000F0000000EULL;
}

__aicore__ inline void init_negf_seed16(__ubuf__ float* negF)
{
    __ubuf__ uint64_t* f64 = reinterpret_cast<__ubuf__ uint64_t*>(negF);
    f64[0] = 0xBF80000080000000ULL;
    f64[1] = 0xC0400000C0000000ULL;
    f64[2] = 0xC0A00000C0800000ULL;
    f64[3] = 0xC0E00000C0C00000ULL;
    f64[4] = 0xC1100000C1000000ULL;
    f64[5] = 0xC1300000C1200000ULL;
    f64[6] = 0xC1500000C1400000ULL;
    f64[7] = 0xC1700000C1600000ULL;
}

template <int32_t N>
__aicore__ inline void iota_i32_fast(__ubuf__ uint32_t* idx0)
{
    init_iota_seed16(idx0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(idx0);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(ip + 16, ip, 16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(ip + 32, ip, 32, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(-1ULL, -1ULL);
    if constexpr (N >= 128) { vadds(ip + 64, ip, 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 256) { vadds(ip + 128, ip, 128, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 512) { vadds(ip + 256, ip, 256, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 1024) { vadds(ip + 512, ip, 512, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 2048) { vadds(ip + 1024, ip, 1024, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}

template <int32_t N>
__aicore__ inline void expand_dual_iota(__ubuf__ int32_t* ip, __ubuf__ float* negF, int32_t step16)
{
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(ip + 16, ip, step16, 1, 1, 1, 8, 8);
    vadds(negF + 16, negF, -16.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(ip + 32, ip, step16 * 2, 1, 1, 1, 8, 8);
    vadds(negF + 32, negF, -32.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(-1ULL, -1ULL);
    if constexpr (N >= 128)
    {
        vadds(ip + 64, ip, step16 * 4, 1, 1, 1, 8, 8);
        vadds(negF + 64, negF, -64.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if constexpr (N >= 256)
    {
        vadds(ip + 128, ip, step16 * 8, 2, 1, 1, 8, 8);
        vadds(negF + 128, negF, -128.0f, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if constexpr (N >= 512)
    {
        vadds(ip + 256, ip, step16 * 16, 4, 1, 1, 8, 8);
        vadds(negF + 256, negF, -256.0f, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

template <int32_t N>
__aicore__ inline void iota_dual_fast(__ubuf__ uint32_t* idx0, __ubuf__ float* negF)
{
    init_iota_seed16(idx0);
    init_negf_seed16(negF);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    expand_dual_iota<N>(reinterpret_cast<__ubuf__ int32_t*>(idx0), negF, 16);
}

template <int32_t N>
__aicore__ inline void iota_pair_negf_fast(__ubuf__ uint32_t* pid, __ubuf__ float* negF)
{
    __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(pid);
    p64[0] = 0x0000000000000000ULL;
    p64[1] = 0x0000000100000001ULL;
    p64[2] = 0x0000000200000002ULL;
    p64[3] = 0x0000000300000003ULL;
    p64[4] = 0x0000000400000004ULL;
    p64[5] = 0x0000000500000005ULL;
    p64[6] = 0x0000000600000006ULL;
    p64[7] = 0x0000000700000007ULL;
    init_negf_seed16(negF);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    expand_dual_iota<N>(reinterpret_cast<__ubuf__ int32_t*>(pid), negF, 8);
}

__aicore__ inline void iota_rpid_negf_2048(__ubuf__ uint32_t* rpid, __ubuf__ float* negF, int32_t kp)
{
    init_negf_seed16(negF);
    __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(rpid);
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i)
    {
        uint64_t rv = static_cast<uint64_t>(static_cast<uint32_t>(kp - 1 - i));
        p64[i] = rv | (rv << 32);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(rpid);
    expand_dual_iota<512>(ip, negF, -8);
    vadds(negF + 512, negF, -512.0f, 8, 1, 1, 8, 8);
    vadds(ip + 512, ip, -256, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(negF + 1024, negF, -1024.0f, 16, 1, 1, 8, 8);
    vadds(ip + 1024, ip, -512, 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline __ubuf__ float* rsort_small(__ubuf__ float* bufA, __ubuf__ float* bufB)
{
    if constexpr (N == 96)
    {
        __ubuf__ float* a1[4] = { bufA, bufA + 64, bufA + 128, bufA };
        vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 0), MRG_CFG(1, 0x7));
        pipe_barrier(PIPE_V);
        return bufB;
    }
    if constexpr (N == 128)
    {
        __ubuf__ float* a1[4] = { bufA, bufA + 64, bufA + 128, bufA + 192 };
        vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 32), MRG_CFG(1, 0xF));
        pipe_barrier(PIPE_V);
        return bufB;
    }
    if constexpr (N == 256)
    {
        __ubuf__ float* a1[4] = { bufA, bufA + 64, bufA + 128, bufA + 192 };
        vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 32), MRG_CFG(2, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a2[4] = { bufB, bufB + 256, bufB, bufB };
        vmrgsort4(bufA, a2, MRG_LEN(128, 128, 0, 0), MRG_CFG(1, 0x3));
        pipe_barrier(PIPE_V);
        return bufA;
    }
    __ubuf__ float* a1[4] = { bufA, bufA + 64, bufA + 128, bufA + 192 };
    vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 32), MRG_CFG(2, 0xF));
    __ubuf__ float* a1b[4] = { bufA + 512, bufA + 576, bufA, bufA };
    vmrgsort4(bufB + 512, a1b, MRG_LEN(32, 32, 0, 0), MRG_CFG(1, 0x3));
    pipe_barrier(PIPE_V);
    __ubuf__ float* a2[4] = { bufB, bufB + 256, bufB + 512, bufB };
    vmrgsort4(bufA, a2, MRG_LEN(128, 128, 64, 0), MRG_CFG(1, 0x7));
    pipe_barrier(PIPE_V);
    return bufA;
}

template <int32_t N>
__aicore__ inline __ubuf__ float* rsort_large(__ubuf__ float* bufA, __ubuf__ float* bufB)
{
    __ubuf__ float* a1[4] = { bufA, bufA + 64, bufA + 128, bufA + 192 };
    if constexpr (N == 384)
    {
        vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 32), MRG_CFG(3, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a2[4] = { bufB, bufB + 256, bufB + 512, bufB };
        vmrgsort4(bufA, a2, MRG_LEN(128, 128, 128, 0), MRG_CFG(1, 0x7));
        pipe_barrier(PIPE_V);
        return bufA;
    }
    if constexpr (N == 512)
    {
        vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 32), MRG_CFG(4, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a2[4] = { bufB, bufB + 256, bufB + 512, bufB + 768 };
        vmrgsort4(bufA, a2, MRG_LEN(128, 128, 128, 128), MRG_CFG(1, 0xF));
        pipe_barrier(PIPE_V);
        return bufA;
    }
    if constexpr (N == 2048)
    {
        vmrgsort4(bufB, a1, MRG_LEN(32, 32, 32, 32), MRG_CFG(16, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a2[4] = { bufB, bufB + 256, bufB + 512, bufB + 768 };
        vmrgsort4(bufA, a2, MRG_LEN(128, 128, 128, 128), MRG_CFG(4, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a3[4] = { bufA, bufA + 1024, bufA + 2048, bufA + 3072 };
        vmrgsort4(bufB, a3, MRG_LEN(512, 512, 512, 512), MRG_CFG(1, 0xF));
        pipe_barrier(PIPE_V);
        return bufB;
    }
    return bufA;
}

template <int32_t N>
__aicore__ inline __ubuf__ float* rsort(__ubuf__ float* bufA, __ubuf__ float* bufB,
                                        __ubuf__ float* sc, __ubuf__ uint32_t* idx)
{
    vbitsort(bufA, sc, idx, static_cast<uint8_t>(N >> 5));
    pipe_barrier(PIPE_V);
    if constexpr (N <= 320)
    {
        return rsort_small<N>(bufA, bufB);
    }
    return rsort_large<N>(bufA, bufB);
}

template <int32_t N>
__aicore__ inline void ext_idx(__ubuf__ uint32_t* dst, __ubuf__ float* props)
{
    auto* p = reinterpret_cast<__ubuf__ uint32_t*>(props);
    vreducev2(dst, p, p, static_cast<uint8_t>(N >> 5), 1, 2, 8, 0);
}

template <int32_t N>
__aicore__ inline void ext_val(__ubuf__ float* dst, __ubuf__ float* props)
{
    auto* p = reinterpret_cast<__ubuf__ uint32_t*>(props);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst), p, p, static_cast<uint8_t>(N >> 5), 1, 1, 8, 0);
}

template <int32_t N, typename T>
__aicore__ inline void pad_tail_t(__ubuf__ T* arr, int32_t k, T val)
{
    if (k >= N) { return; }
    int32_t b = k >> 6;
    int32_t o = k & 63;
    if (o != 0)
    {
        set_vector_mask(0ULL, ~((1ULL << o) - 1ULL));
        vector_dup(arr + (b << 6), val, 1, 1, 1, 8, 0);
        ++b;
        set_vector_mask(-1ULL, -1ULL);
    }
    int32_t rem = (N >> 6) - b;
    if (rem > 0) { vector_dup(arr + (b << 6), val, static_cast<uint8_t>(rem), 1, 1, 8, 0); }
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline void pad_tail(__ubuf__ float* arr, int32_t k, float val)
{
    pad_tail_t<N, float>(arr, k, val);
}

__aicore__ inline void pad_tail_high512(__ubuf__ float* arr, int32_t k, float val)
{
    if (k < 512 && k >= 448)
    {
        set_vector_mask(0ULL, ~((1ULL << (k - 448)) - 1ULL));
        vector_dup(arr + 448, val, 1, 1, 1, 8, 0);
        set_vector_mask(-1ULL, -1ULL);
    }
}

__aicore__ inline uint64_t mask_any(__ubuf__ const uint8_t* m, int32_t count)
{
    __ubuf__ const uint64_t* m64 = reinterpret_cast<__ubuf__ const uint64_t*>(m);
    const int32_t fw = count >> 6;
    const int32_t rb = count & 63;
    uint64_t acc = 0ULL;
    for (int32_t w = 0; w < fw; ++w) { acc |= m64[w]; }
    if (rb > 0) { acc |= (m64[fw] & ((1ULL << rb) - 1ULL)); }
    return acc;
}

__aicore__ inline void vxor16_single(__ubuf__ uint16_t* a0, __ubuf__ uint16_t* b0,
                                     __ubuf__ uint16_t* t0, uint8_t rep)
{
    vor(t0, a0, b0, rep, 1, 1, 1, 8, 8, 8);
    vand(a0, a0, b0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vnot(a0, a0, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(a0, t0, a0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline void fast_xor_i32_to_u64(__ubuf__ int32_t* s, __ubuf__ int32_t* t,
                                           __ubuf__ int32_t* hxA, __ubuf__ int32_t* hxB, int32_t k)
{
    static constexpr uint8_t REP32 = static_cast<uint8_t>(N >> 6);
    vmuls(hxB, t, 3, REP32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(hxA, s, hxB, REP32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    pad_tail_t<N, int32_t>(hxA, k, 0);
    __ubuf__ uint16_t* a0 = reinterpret_cast<__ubuf__ uint16_t*>(hxA);
    __ubuf__ uint16_t* p0 = reinterpret_cast<__ubuf__ uint16_t*>(hxB);
    vxor16_single(a0, a0 + 512, p0, 4);
    vxor16_single(a0, a0 + 256, p0, 2);
    vxor16_single(a0, a0 + 128, p0, 1);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vxor16_single(a0, a0 + 64, p0, 1);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vxor16_single(a0, a0 + 32, p0, 1);
    set_vector_mask(0ULL, 0xFFFFULL);
    vxor16_single(a0, a0 + 16, p0, 1);
    set_vector_mask(-1ULL, -1ULL);
}

__aicore__ inline uint32_t reduce_u32_8(__ubuf__ const void* buf)
{
    const __ubuf__ uint64_t* q = reinterpret_cast<const __ubuf__ uint64_t*>(buf);
    uint64_t r = q[0] ^ q[1] ^ q[2] ^ q[3];
    return static_cast<uint32_t>(r) ^ static_cast<uint32_t>(r >> 32);
}

__aicore__ inline void fast_xor_2048_5st(__ubuf__ int32_t* s, __ubuf__ int32_t* t,
                                         __ubuf__ int32_t* hxA, __ubuf__ int32_t* hxB, int32_t k)
{
    vmuls(hxB, t, 3, 32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(hxA, s, hxB, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    pad_tail_t<2048, int32_t>(hxA, k, 0);
    __ubuf__ uint16_t* a0 = reinterpret_cast<__ubuf__ uint16_t*>(hxA);
    __ubuf__ uint16_t* p0 = reinterpret_cast<__ubuf__ uint16_t*>(hxB);
    vxor16_single(a0, a0 + 2048, p0, 16);
    vxor16_single(a0, a0 + 1024, p0, 8);
    vxor16_single(a0, a0 + 512, p0, 4);
    vxor16_single(a0, a0 + 256, p0, 2);
    vxor16_single(a0, a0 + 128, p0, 1);
}

__aicore__ inline uint32_t reduce_u32_64(__ubuf__ const void* buf)
{
    const __ubuf__ uint64_t* q = reinterpret_cast<const __ubuf__ uint64_t*>(buf);
    uint64_t r = 0ULL;
    #pragma unroll
    for (int32_t i = 0; i < 32; i += 4) { r ^= q[i] ^ q[i + 1] ^ q[i + 2] ^ q[i + 3]; }
    return static_cast<uint32_t>(r) ^ static_cast<uint32_t>(r >> 32);
}

}  // namespace g71c

#endif  // COALESCE_SORT_UTILS_H_
