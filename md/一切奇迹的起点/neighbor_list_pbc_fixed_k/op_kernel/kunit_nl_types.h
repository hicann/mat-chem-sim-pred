/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_TYPES_H
#define QIJI_NL_KUNIT_TYPES_H

#include <cstdint>
#include "kernel_operator.h"

#ifdef __DAV_C220_CUBE__
#define NL_SEC_ANCHOR __attribute__((section(".text.00_hot"), aligned(256)))
#define NL_SEC_HOT __attribute__((section(".text.zz_aic"), aligned(64)))
#define NL_SEC_SLAB __attribute__((section(".text.zz_aic"), aligned(64)))
#define NL_SEC_GRID __attribute__((section(".text.zz_aic"), aligned(64)))
#define NL_SEC_COLD __attribute__((section(".text.zz_aic"), aligned(64)))
#else
#define NL_SEC_ANCHOR __attribute__((section(".text.00_hot"), aligned(256)))
#define NL_SEC_HOT __attribute__((section(".text.00_hot"), aligned(256)))
#define NL_SEC_SLAB __attribute__((section(".text.01_med"), aligned(256)))
#define NL_SEC_GRID __attribute__((section(".text.02_csr"), aligned(4096)))
#define NL_SEC_COLD __attribute__((section(".text.zz_cold"), aligned(256)))
#endif

namespace qiji_nl_pbc {

struct NlLimits {
    static constexpr int64_t kTopKLimit = 128;
    static constexpr int64_t kMicroAtomCap = 16;
    static constexpr int64_t kDirectAtomCap = 2048;
    static constexpr int32_t kGridHashBuckets = 1 << 15;
    static constexpr int32_t kMaxGridWorkers = 40;
    static constexpr int32_t kBucketPassChunk = 3072;
    static constexpr int32_t kCellCandCap = 480;
    static constexpr int32_t kCellAlignedCap = 512;
};

struct SingleAtomUb {
    static constexpr uint64_t kNumOff = 0;
    static constexpr uint64_t kDistOff = 4096;
    static constexpr uint64_t kIdxOff = 12288;
};

struct MicroUb {
    static constexpr uint64_t kBoxOff = 0;
    static constexpr uint64_t kPosOff = 256;
    static constexpr uint64_t kWorkOff = 4096;
    static constexpr uint64_t kOutNum = 16384;
    static constexpr uint64_t kOutDist = 20480;
    static constexpr uint64_t kOutIdx = 36864;
};

struct MediumTiledUb {
    static constexpr uint64_t kBoxOff = 0;
    static constexpr uint64_t kNumOff = 512;
    static constexpr uint64_t kDistOff = 1024;
    static constexpr uint64_t kIdxOff = 9216;
    static constexpr uint64_t kPosOff = 17408;
    static constexpr uint64_t kSoaOff = 42496;
    static constexpr uint64_t kWorkOff = 92160;
};

enum class NlSolverRegime : uint8_t {
    SingleAtomUnit = 0,
    SingleAtomBatch = 1,
    MicroSingleSmall = 2,
    MicroSingleSplit = 3,
    MicroBatched = 4,
    MicroLargeBatch = 5,
    DirectCompactTile = 6,
    BatchSlabVector = 7,
    MediumTiledScan = 8,
    SpatialCellGrid = 9
};

struct NlDispatchArgs {
    __gm__ const float* pos;
    __gm__ const float* box;
    __gm__ int32_t* idx;
    __gm__ float* dist;
    __gm__ int32_t* num;
    __gm__ uint32_t* workspace;
    int64_t num_batches;
    int64_t num_atoms;
    int64_t top_k;
    float r_cut;
    int32_t grid_chunks;
    uint32_t regime;
};

using NlSyncEvent = decltype(EVENT_ID0);

template <typename T>
__aicore__ __attribute__((always_inline)) inline int32_t nl_i32(T v) {
    return static_cast<int32_t>(v);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline int64_t nl_i64(T v) {
    return static_cast<int64_t>(v);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline uint8_t nl_u8(T v) {
    return static_cast<uint8_t>(v);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline uint16_t nl_u16(T v) {
    return static_cast<uint16_t>(v);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline uint32_t nl_u32(T v) {
    return static_cast<uint32_t>(v);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline uint64_t nl_u64(T v) {
    return static_cast<uint64_t>(v);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T* ub_ptr(uint64_t byte_off) {
    return reinterpret_cast<__ubuf__ T*>(byte_off);
}

template <typename T, typename U>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T* ub_ptr(__ubuf__ U* raw_ptr) {
    return reinterpret_cast<__ubuf__ T*>(raw_ptr);
}

template <typename T, typename U>
__aicore__ __attribute__((always_inline)) inline const __ubuf__ T* ub_ccast(const __ubuf__ U* raw_ptr) {
    return reinterpret_cast<const __ubuf__ T*>(raw_ptr);
}

__aicore__ __attribute__((always_inline)) inline float nl_inf_f32() {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = 0x7F800000u;
    return cvt.f;
}

__aicore__ __attribute__((always_inline)) inline float nl_abs_f32(float x) {
    return (x < 0.0f) ? (-x) : x;
}

__aicore__ __attribute__((always_inline)) inline uint64_t encode_problem_dims(
    int64_t num_batches, int64_t num_atoms, int64_t top_k) {
    return (nl_u64(nl_u32(num_batches)) << 32) | (nl_u64(nl_u32(num_atoms)) << 16) | nl_u64(nl_u32(top_k));
}

__aicore__ constexpr uint64_t mrgsort_cfg_word(uint8_t rep, uint8_t vbit) {
    return static_cast<uint64_t>(rep) | (static_cast<uint64_t>(vbit) << 8);
}

__aicore__ constexpr uint64_t mrgsort_len_word(uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3) {
    return static_cast<uint64_t>(l0) | (static_cast<uint64_t>(l1) << 16) |
        (static_cast<uint64_t>(l2) << 32) | (static_cast<uint64_t>(l3) << 48);
}

__aicore__ __attribute__((always_inline)) inline int32_t ctz32_fast(uint32_t x) {
    if (x == 0u) {
        return 32;
    }
    return static_cast<int32_t>(__builtin_ctz(x));
}

__aicore__ __attribute__((always_inline)) inline int32_t ctz64_fast(uint64_t x) {
    if (x == 0ULL) {
        return 64;
    }
    return static_cast<int32_t>(__builtin_ctzll(x));
}

}

#endif
