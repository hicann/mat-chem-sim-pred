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

#include <cstdint>
#include "kernel_operator.h"
#include "radial_basis_batch_ub_maps.h"

#ifdef __DAV_C220_VEC__
namespace radial_opt {

constexpr double PI_F64_VAL = 3.14159265358979323846;
constexpr double SINC_C4_D = 2.6089881976e-06;
constexpr double COS_C4_D = 2.3194991401e-05;

#define SP1_U_F   (-40.254759280034973f)
#define SP0_U_F   (1502.6500091846885f)
#define SQ1_U_F   (-35.679411281794696f)
#define SQ0_U_F   (255.07626385139878f)
#define CP1_U_F   (-38.546563177770615f)
#define CP0_U_F   (933.24086310902555f)
#define CQ1_U_F   (-21.190264024886614f)
#define CQ0_U_F   (46.196815315238399f)
#define NEG4_S2_F (-2.7227277660163883e-11f)

constexpr uint8_t VSEL_TENSOR = static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE);

template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint8_t* UbU8() {
    return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint16_t* UbU16() {
    return reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint32_t* UbU32() {
    return reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ int32_t* UbI32() {
    return reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ float* UbF32() {
    return reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ half* UbF16() {
    return reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline const volatile __ubuf__ uint64_t* UbVolU64() {
    return reinterpret_cast<const volatile __ubuf__ uint64_t*>(static_cast<uintptr_t>(OFF));
}
template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline const volatile __ubuf__ uint32_t* UbVolU32() {
    return reinterpret_cast<const volatile __ubuf__ uint32_t*>(static_cast<uintptr_t>(OFF));
}

template <uint32_t DST_OFF, bool IS_B16, bool FAST_ALIGNED = false>
static __aicore__ __attribute__((always_inline)) inline void LoadGmToUb(__gm__ uint8_t* src, uint32_t nbytes) {
    if constexpr (FAST_ALIGNED) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbU8<DST_OFF>()),
                        reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
        return;
    }
    uint32_t chk = nbytes | static_cast<uint32_t>(reinterpret_cast<uint64_t>(src));
    if (__builtin_expect((chk & 31u) == 0u, 1)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbU8<DST_OFF>()),
                        reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if constexpr (IS_B16) {
        copy_gm_to_ubuf_align_b16(UbF16<DST_OFF>(), reinterpret_cast<__gm__ half*>(src),
                                   0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbF32<DST_OFF>(), reinterpret_cast<__gm__ float*>(src),
                                   0, 1, nbytes, 0, 0, 0, 0);
    }
}

template <uint32_t SRC_OFF, bool IS_B16, bool FAST_ALIGNED = false>
static __aicore__ __attribute__((always_inline)) inline void StoreUbToGm(__gm__ uint8_t* dst, uint32_t nbytes) {
    if constexpr (FAST_ALIGNED) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(UbU8<SRC_OFF>()),
                        0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
        return;
    }
    uint32_t chk = nbytes | static_cast<uint32_t>(reinterpret_cast<uint64_t>(dst));
    if (__builtin_expect((chk & 31u) == 0u, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(UbU8<SRC_OFF>()),
                        0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if constexpr (IS_B16) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half*>(dst), UbF16<SRC_OFF>(),
                                   0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(dst), UbF32<SRC_OFF>(),
                                   0, 1, nbytes, 0, 0, 0, 0);
    }
}

template <uint32_t DST_OFF, bool FAST_ALIGNED = false>
static __aicore__ __attribute__((always_inline)) inline void LoadB32(__gm__ uint8_t* src, uint32_t nbytes) {
    LoadGmToUb<DST_OFF, false, FAST_ALIGNED>(src, nbytes);
}

template <uint32_t DST_OFF, bool FAST_ALIGNED = false>
static __aicore__ __attribute__((always_inline)) inline void LoadB16(__gm__ uint8_t* src, uint32_t nbytes) {
    LoadGmToUb<DST_OFF, true, FAST_ALIGNED>(src, nbytes);
}

template <uint32_t SRC_OFF, bool FAST_ALIGNED = false>
static __aicore__ __attribute__((always_inline)) inline void StoreB32(__gm__ uint8_t* dst, uint32_t nbytes) {
    StoreUbToGm<SRC_OFF, false, FAST_ALIGNED>(dst, nbytes);
}

template <uint32_t SRC_OFF, bool FAST_ALIGNED = false>
static __aicore__ __attribute__((always_inline)) inline void StoreB16(__gm__ uint8_t* dst, uint32_t nbytes) {
    StoreUbToGm<SRC_OFF, true, FAST_ALIGNED>(dst, nbytes);
}

static __aicore__ __attribute__((always_inline)) inline bool ComputeCoreSlicePacked(
    uint32_t totalRows, uint32_t usedCores, uint32_t baseUnits, uint32_t extraCores,
    uint32_t cid, uint64_t& startRow, uint64_t& myRows) {
    if (__builtin_expect(usedCores == 1u, 0)) {
        if (cid != 0u) return false;
        startRow = 0ULL;
        myRows = static_cast<uint64_t>(totalRows);
        return myRows > 0ULL;
    }
    if (cid >= usedCores) return false;
    uint64_t startU = static_cast<uint64_t>(cid) * static_cast<uint64_t>(baseUnits) +
                      static_cast<uint64_t>((cid < extraCores) ? cid : extraCores);
    uint64_t myU = static_cast<uint64_t>(baseUnits) + ((cid < extraCores) ? 1ULL : 0ULL);
    startRow = startU << 6;
    if (startRow >= static_cast<uint64_t>(totalRows)) return false;
    uint64_t endRow = (startU + myU) << 6;
    if (endRow > static_cast<uint64_t>(totalRows)) endRow = static_cast<uint64_t>(totalRows);
    myRows = endRow - startRow;
    return myRows > 0ULL;
}

static __aicore__ __attribute__((always_inline)) inline bool InitStreamSliceAndCache(
    uint64_t p0, uint32_t baseUnits, uint32_t cid,
    GM_ADDR& dGm, GM_ADDR& idxGm, GM_ADDR& outGm,
    uint64_t& startRow, uint64_t& remRows) {
    uint32_t totalRows = static_cast<uint32_t>(p0);
    uint32_t usedCores = static_cast<uint32_t>((p0 >> 40) & 255ULL);
    uint32_t extraCores = static_cast<uint32_t>((p0 >> 48) & 255ULL);
    if (!ComputeCoreSlicePacked(totalRows, usedCores, baseUnits, extraCores, cid, startRow, remRows)) {
        return false;
    }
#ifndef ASCENDC_CPU_DEBUG
    uint32_t cacheMode = static_cast<uint32_t>((p0 >> 38) & 3ULL);
    if ((cacheMode & 1u) != 0u) {
        outGm = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
            outGm, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    if ((cacheMode & 2u) != 0u) {
        dGm = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::READ>(
            dGm, AscendC::CacheMode::CACHE_MODE_DISABLE);
        idxGm = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::READ>(
            idxGm, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#endif
    return true;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t TakeNextTileRows(
    uint64_t& rem, uint32_t cap) {
    if (rem == 0ULL) return 0u;
    uint32_t n = (rem > cap) ? cap : static_cast<uint32_t>(rem);
    rem -= static_cast<uint64_t>(n);
    return n;
}

static __aicore__ __attribute__((always_inline)) inline void InitStreamPipeFlags() {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void DrainStreamPipes() {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t MV_OFF, uint32_t M_ALL1_OFF, uint32_t M_ALL0_OFF>
static __aicore__ __attribute__((always_inline)) inline uint32_t ClassifyValidFast(uint32_t rows) {
    uint32_t full32 = rows >> 5;
    uint64_t fmask = (full32 >= 64u) ? ~0ULL : ((1ULL << full32) - 1ULL);
    uint64_t m1 = UbVolU64<M_ALL1_OFF>()[0] & fmask;
    uint64_t m0 = UbVolU64<M_ALL0_OFF>()[0] & fmask;
    uint32_t rem32 = rows & 31u;
    bool allV = (m1 == fmask);
    bool all0 = (m0 == fmask);
    if (__builtin_expect(rem32 != 0u, 0)) {
        uint32_t tmask = (1u << rem32) - 1u;
        uint32_t tw = UbVolU32<MV_OFF>()[full32] & tmask;
        allV = allV && (tw == tmask);
        all0 = all0 && (tw == 0u);
    }
    if (__builtin_expect(allV, 1)) return 2u;
    if (all0) return 0u;
    return 1u;
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline uint32_t WaitAndClassifyNextSlot(
    uint32_t cur, uint32_t nxtRows) {
    if (cur == 0u) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        return ClassifyValidFast<M::M_VALID1, M::M_ALL1_1, M::M_ALL0_1>(nxtRows);
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return ClassifyValidFast<M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0>(nxtRows);
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline bool AdvanceStreamTileState(
    uint32_t& cur, uint32_t& cls, uint32_t& curRows, uint32_t& nxtRows, uint32_t nextNxtRows) {
    if (nxtRows == 0u) return false;
    cls = WaitAndClassifyNextSlot<M>(cur, nxtRows);
    curRows = nxtRows;
    nxtRows = nextNxtRows;
    cur ^= 1u;
    return true;
}

template <uint32_t F0, uint32_t F1>
static __aicore__ __attribute__((always_inline)) inline void LoadVa01Src2Exact() {
    uint64_t va[8];
    va[0] = F0; va[1] = F1; va[2] = F0; va[3] = F0;
    va[4] = F0; va[5] = F0; va[6] = F0; va[7] = F0;
    set_va_reg_sb(VA0, va);
    va[0] = F0 + 32u; va[1] = F1 + 32u; va[2] = F0 + 32u; va[3] = F0 + 32u;
    va[4] = F0 + 32u; va[5] = F0 + 32u; va[6] = F0 + 32u; va[7] = F0 + 32u;
    set_va_reg_sb(VA1, va);
}

template <uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3,
          uint32_t F4, uint32_t F5, uint32_t F6, uint32_t F7>
static __aicore__ __attribute__((always_inline)) inline void LoadVa01Src8Exact() {
    uint64_t va[8];
    va[0] = F0; va[1] = F1; va[2] = F2; va[3] = F3;
    va[4] = F4; va[5] = F5; va[6] = F6; va[7] = F7;
    set_va_reg_sb(VA0, va);
    va[0] = F0 + 32u; va[1] = F1 + 32u; va[2] = F2 + 32u; va[3] = F3 + 32u;
    va[4] = F4 + 32u; va[5] = F5 + 32u; va[6] = F6 + 32u; va[7] = F7 + 32u;
    set_va_reg_sb(VA1, va);
}

template <uint32_t F0, uint32_t STEP>
static __aicore__ __attribute__((always_inline)) inline void LoadVa01Src8Gen(uint32_t nb) {
    uint64_t va[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        va[k] = static_cast<uint64_t>(F0 + ((k < nb) ? (k * STEP) : 0u));
    }
    set_va_reg_sb(VA0, va);
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        va[k] = static_cast<uint64_t>(F0 + ((k < nb) ? (k * STEP) : 0u) + 32u);
    }
    set_va_reg_sb(VA1, va);
}

template <uint32_t DST_BASE, bool USE_VA45>
static __aicore__ __attribute__((always_inline)) inline void LoadVaDst8Impl() {
    uint64_t va[8];
    va[0] = DST_BASE + (0u << 5);  va[1] = DST_BASE + (8u << 5);
    va[2] = DST_BASE + (1u << 5);  va[3] = DST_BASE + (9u << 5);
    va[4] = DST_BASE + (2u << 5);  va[5] = DST_BASE + (10u << 5);
    va[6] = DST_BASE + (3u << 5);  va[7] = DST_BASE + (11u << 5);
    if constexpr (USE_VA45) {
        set_va_reg_sb(VA4, va);
    } else {
        set_va_reg_sb(VA2, va);
    }
    va[0] = DST_BASE + (4u << 5);  va[1] = DST_BASE + (12u << 5);
    va[2] = DST_BASE + (5u << 5);  va[3] = DST_BASE + (13u << 5);
    va[4] = DST_BASE + (6u << 5);  va[5] = DST_BASE + (14u << 5);
    va[6] = DST_BASE + (7u << 5);  va[7] = DST_BASE + (15u << 5);
    if constexpr (USE_VA45) {
        set_va_reg_sb(VA5, va);
    } else {
        set_va_reg_sb(VA3, va);
    }
}

template <uint32_t DST_BASE>
static __aicore__ __attribute__((always_inline)) inline void LoadVa23Dst8() {
    LoadVaDst8Impl<DST_BASE, false>();
}

template <uint32_t DST_BASE>
static __aicore__ __attribute__((always_inline)) inline void LoadVa45Dst8() {
    LoadVaDst8Impl<DST_BASE, true>();
}

template <uint32_t F0_BASE, uint32_t F8_BASE, uint32_t STEP>
static __aicore__ __attribute__((always_inline)) inline void LoadVa01Src16SplitExact() {
    uint64_t va[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        va[k] = static_cast<uint64_t>(F0_BASE + k * STEP);
    }
    set_va_reg_sb(VA0, va);
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        va[k] = static_cast<uint64_t>(F8_BASE + k * STEP);
    }
    set_va_reg_sb(VA1, va);
}

template <uint32_t F0_BASE, uint32_t F8_BASE, uint32_t STEP>
static __aicore__ __attribute__((always_inline)) inline void LoadVa01Src16Split(uint32_t nb) {
    uint64_t va[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        va[k] = static_cast<uint64_t>(F0_BASE + k * STEP);
    }
    set_va_reg_sb(VA0, va);
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        va[k] = static_cast<uint64_t>(((8u + k) < nb) ? (F8_BASE + k * STEP) : F0_BASE);
    }
    set_va_reg_sb(VA1, va);
}

template <uint32_t DST_BASE, bool USE_VA45>
static __aicore__ __attribute__((always_inline)) inline void LoadVaDst16Impl() {
    uint64_t va[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        va[i] = static_cast<uint64_t>(DST_BASE + (i << 5));
    }
    if constexpr (USE_VA45) {
        set_va_reg_sb(VA4, va);
    } else {
        set_va_reg_sb(VA2, va);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        va[i] = static_cast<uint64_t>(DST_BASE + ((8u + i) << 5));
    }
    if constexpr (USE_VA45) {
        set_va_reg_sb(VA5, va);
    } else {
        set_va_reg_sb(VA3, va);
    }
}

template <uint32_t DST_BASE>
static __aicore__ __attribute__((always_inline)) inline void LoadVa23Dst16() {
    LoadVaDst16Impl<DST_BASE, false>();
}

template <uint32_t DST_BASE>
static __aicore__ __attribute__((always_inline)) inline void LoadVa45Dst16() {
    LoadVaDst16Impl<DST_BASE, true>();
}

template <uint32_t PACK_M_OFF>
static __aicore__ __attribute__((always_inline)) inline void InitPackMask(uint32_t nb, uint8_t reps = 4) {
    uint32_t mask32 = 0u;
    if (nb <= 7u) {
        uint32_t m = (1u << nb) - 1u;
        mask32 = m | (m << 8) | (m << 16) | (m << 24);
    } else {
        uint32_t m = (1u << nb) - 1u;
        mask32 = m | (m << 16);
    }
    vector_dup(UbU32<PACK_M_OFF>(), mask32, reps, 1, 1, 8, 8);
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__
