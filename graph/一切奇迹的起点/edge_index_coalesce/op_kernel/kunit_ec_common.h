/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_COMMON_H
#define KUNIT_EC_COMMON_H

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"

namespace ec_coal_dev {

static constexpr uint32_t kEcGroupMask = 0xfffu;
static constexpr uint32_t kEcCycleMark = 0x80000000u;

static constexpr int32_t kEcRtFallback = 0;
static constexpr int32_t kEcRtTinyFixed = 1;
static constexpr int32_t kEcRtTinyRaw = 2;
static constexpr int32_t kEcRtKp1Fast = 3;
static constexpr int32_t kEcRtKp1Gen = 4;
static constexpr int32_t kEcRtUniqD8 = 5;
static constexpr int32_t kEcRtUniqD4 = 6;
static constexpr int32_t kEcRtNoAttr = 7;
static constexpr int32_t kEcRtLocPairs = 8;
static constexpr int32_t kEcRtLocGen = 9;
static constexpr int32_t kEcRtNomir = 10;
static constexpr int32_t kEcRtSpecR = 11;
static constexpr int32_t kEcRtMirrorZg = 12;
static constexpr int32_t kEcRtGen20 = 13;

struct EcKernelArgs {
    __gm__ const int32_t* src;
    __gm__ const int32_t* dst;
    __gm__ int32_t* inverse;
    __gm__ const float* attr;
    __gm__ int32_t* outSrc;
    __gm__ int32_t* outDst;
    __gm__ float* outAttr;
    int64_t numEdges;
    int64_t numUnique;
    int64_t attrDim;
    int64_t numNodes;
    int32_t hasAttr;
    int32_t routeId;
    int32_t padN;
    int32_t fixedD;
    int32_t largeNodes;
    int32_t blocks;
};

__aicore__ __attribute__((always_inline)) inline int32_t EcSafeDivI32(int32_t num, int32_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ __attribute__((always_inline)) inline float EcSafeNegInvF32(int32_t den)
{
    if (den == 0) {
        return 0.0f;
    }
    return -1.0f / static_cast<float>(den);
}

#ifndef __DAV_C220_CUBE__

template <typename T>
__aicore__ __attribute__((always_inline)) inline __ubuf__ T* EcUbPtr(uint64_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(byteOff);
}

struct EcBaseLayout {
    __ubuf__ int32_t* s;
    __ubuf__ int32_t* t;
    __ubuf__ float* scoresPad;
    __ubuf__ float* scores;
    __ubuf__ float* sf;
    __ubuf__ float* tf;
    __ubuf__ uint32_t* idx0;
    __ubuf__ uint32_t* ord;
    __ubuf__ float* bufA;
    __ubuf__ float* bufB;
    __ubuf__ uint32_t* idx4;
    uint64_t auxOff;
};

template <int32_t N>
__aicore__ __attribute__((always_inline)) inline EcBaseLayout EcMakeBaseLayout()
{
    EcBaseLayout l{};
    l.s = EcUbPtr<int32_t>(0);
    l.t = EcUbPtr<int32_t>(static_cast<uint64_t>(N + 16) * 4u);
    l.scoresPad = EcUbPtr<float>(static_cast<uint64_t>(2 * N + 32) * 4u);
    l.scores = l.scoresPad + 8;
    l.sf = EcUbPtr<float>(static_cast<uint64_t>(3 * N + 48) * 4u);
    l.tf = EcUbPtr<float>(static_cast<uint64_t>(4 * N + 48) * 4u);
    l.idx0 = EcUbPtr<uint32_t>(static_cast<uint64_t>(5 * N + 48) * 4u);
    l.ord = EcUbPtr<uint32_t>(static_cast<uint64_t>(6 * N + 48) * 4u);
    l.bufA = EcUbPtr<float>(static_cast<uint64_t>(7 * N + 48) * 4u);
    l.bufB = EcUbPtr<float>(static_cast<uint64_t>(9 * N + 48) * 4u);
    l.idx4 = EcUbPtr<uint32_t>(static_cast<uint64_t>(11 * N + 48) * 4u);
    l.auxOff = static_cast<uint64_t>(12 * N + 48) * 4u;
    return l;
}

struct EcMaskRegs {
    __ubuf__ uint8_t* maskS;
    __ubuf__ uint8_t* maskD;
    __ubuf__ uint8_t* maskNew;
    __ubuf__ uint8_t* maskFirst;
    __ubuf__ uint16_t* bit0;
};

__aicore__ __attribute__((always_inline)) inline EcMaskRegs EcMakeMaskRegs(uint64_t auxOff)
{
    EcMaskRegs m{};
    m.maskS = EcUbPtr<uint8_t>(auxOff + 0u);
    m.maskD = EcUbPtr<uint8_t>(auxOff + 1024u);
    m.maskNew = EcUbPtr<uint8_t>(auxOff + 1280u);
    m.maskFirst = EcUbPtr<uint8_t>(auxOff + 1536u);
    m.bit0 = EcUbPtr<uint16_t>(auxOff + 1792u);
    return m;
}

__aicore__ __attribute__((always_inline)) inline void EcMaskNormAll()
{
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
}

__aicore__ __attribute__((always_inline)) inline void EcMaskNormBits(uint64_t loMask)
{
    set_mask_norm();
    set_vector_mask(0, loMask);
}

__aicore__ __attribute__((always_inline)) inline void EcMaskCount(int32_t count)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(count));
}

#endif

}

#endif
