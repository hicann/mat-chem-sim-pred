/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_TYPES_H
#define KUNIT_SG_TYPES_H

#include <cstdint>
#include "kernel_operator.h"

namespace sg_kunit {

enum SgRouteCode : uint32_t {
    SG_ROUTE_TINY = 0U,
    SG_ROUTE_MICRO = 1U,
    SG_ROUTE_DEKKER = 2U,
    SG_ROUTE_SPLITK_SINGLE = 3U,
    SG_ROUTE_SPLITK_DUAL = 4U,
    SG_ROUTE_SLIM_RHS32 = 5U,
    SG_ROUTE_SWIZ_SINGLE = 6U,
    SG_ROUTE_SWIZ_DUAL = 7U,
    SG_ROUTE_REUSE_WAVE = 8U,
    SG_ROUTE_GENERAL_TILED = 9U,
    SG_ROUTE_OUTER_K1 = 10U,
    SG_ROUTE_FALLBACK = 11U
};

struct SgKernelCfg {
    int32_t batch;
    int32_t m;
    int32_t n;
    int32_t k;
    uint32_t route;
    uint32_t trFlags;
    int32_t p0;
    int32_t p1;
    int32_t ks;
    int32_t splitPacked;
};

union SgBitsF32 {
    float f32;
    uint32_t u32;
};

__aicore__ static inline uint32_t FloatToBits(float v)
{
    SgBitsF32 box{};
    box.f32 = v;
    return box.u32;
}

__aicore__ static inline float Pow2ScaleF32(int32_t expShift)
{
    SgBitsF32 box{};
    box.u32 = static_cast<uint32_t>(127 + expShift) << 23U;
    return box.f32;
}

__aicore__ static inline int32_t SafeDiv32(int32_t num, int32_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ static inline int32_t SafeMod32(int32_t num, int32_t den)
{
    if (den == 0) {
        return 0;
    }
    return num % den;
}

__aicore__ static inline int64_t SafeDiv64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ static inline int64_t SafeMod64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num % den;
}

__aicore__ static inline int32_t UnpackExpHi(int32_t packed)
{
    const uint32_t raw = static_cast<uint32_t>(packed) >> 16U;
    return static_cast<int32_t>(static_cast<int16_t>(raw & 0xFFFFU));
}

__aicore__ static inline int32_t UnpackExpLo(int32_t packed)
{
    const uint32_t raw = static_cast<uint32_t>(packed) & 0xFFFFU;
    return static_cast<int32_t>(static_cast<int16_t>(raw));
}

}

#endif
