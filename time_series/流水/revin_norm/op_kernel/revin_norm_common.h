/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REVIN_NORM_COMMON_H_
#define REVIN_NORM_COMMON_H_

#include <cstdint>
#include "kernel_operator.h"
#ifndef REVIN_NORM_OPP
#include "revin_norm_tiling.h"
#else
struct AffineShapeArgs
{
    uint16_t b;
    uint16_t l;
    uint16_t c;
    uint16_t aff;
};
#endif

namespace {
namespace revin_ls_v24 {

enum EngineKind : uint32_t {
    ENG_MIX_FAST   = 0u,
    ENG_DIE_BATCH  = 1u,
    ENG_DIE_SPLIT  = 2u,
    ENG_AFFINE_GEN = 3u,
};

union FloatBits {
    float    f;
    uint32_t u;
};

struct UbArena {
    uint32_t offset;
    __aicore__ __attribute__((always_inline)) inline UbArena() : offset(0u) {}

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline __ubuf__ T* Alloc(uint32_t elems)
    {
        uint32_t bytes = ((elems * static_cast<uint32_t>(sizeof(T))) + 31u) & ~31u;
        if (bytes >= 1024u && (bytes & 511u) == 0u) {
            bytes += 64u;
        }
        __ubuf__ T* ptr = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(offset));
        offset += bytes;
        return ptr;
    }

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline __ubuf__ T* AllocTight(uint32_t elems)
    {
        uint32_t bytes = ((elems * static_cast<uint32_t>(sizeof(T))) + 31u) & ~31u;
        __ubuf__ T* ptr = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(offset));
        offset += bytes;
        return ptr;
    }
};

struct PipeUtil {
    static __aicore__ __attribute__((always_inline)) inline float QuietNaN()
    {
        FloatBits fb;
        fb.u = 0x7FC00000u;
        return fb.f;
    }

    static __aicore__ __attribute__((always_inline)) inline uint32_t SafeDivU32(uint32_t num, uint32_t den)
    {
        if (den == 0u) {
            return 0u;
        }
        return num / den;
    }

    static __aicore__ __attribute__((always_inline)) inline uint32_t SafeModU32(uint32_t num, uint32_t den)
    {
        if (den == 0u) {
            return 0u;
        }
        return num % den;
    }

    static __aicore__ __attribute__((always_inline)) inline float SafeDivF32(float num, float den)
    {
        if (den == 0.0f) {
            return 0.0f;
        }
        return num / den;
    }

    static __aicore__ __attribute__((always_inline)) inline float SafeRcpF32(float den)
    {
        if (den == 0.0f) {
            return 0.0f;
        }
        return 1.0f / den;
    }

    static __aicore__ __attribute__((always_inline)) inline float SafeRcpU32(uint32_t n)
    {
        const float den = static_cast<float>(static_cast<int32_t>(n));
        if (den == 0.0f || den < 0.0f) {
            return 0.0f;
        }
        return 1.0f / den;
    }

    static __aicore__ __attribute__((always_inline)) inline float FastSqrt(float v)
    {
        if (v == 0.0f || v < 0.0f) {
            return 0.0f;
        }
        FloatBits fb;
        fb.f = v;
        fb.u = (fb.u >> 1) + 0x1FC00000u;
        float r = fb.f;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            if (r == 0.0f || r < 0.0f) {
                return 0.0f;
            }
            r = 0.5f * (r + v / r);
        }
        return r;
    }

    static __aicore__ __attribute__((always_inline)) inline void MaskLanes(uint32_t count)
    {
        if (count >= 64u) {
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        } else if (count > 0u) {
            set_vector_mask(0ULL, (1ULL << count) - 1ULL);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadF32(
        __ubuf__ float* dst, __gm__ const float* src, uint32_t n)
    {
        copy_gm_to_ubuf(dst, const_cast<__gm__ float*>(src), 0, 1, static_cast<uint16_t>((n + 7u) >> 3), 0, 0);
    }

    static __aicore__ __attribute__((always_inline)) inline void StoreF32(
        __gm__ float* dst, __ubuf__ float* src, uint32_t n)
    {
        if ((n & 7u) == 0u) {
            copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void*>(dst),
                reinterpret_cast<__ubuf__ void*>(src),
                0, 1, n * 4u, 0, 0, 0, 0);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void NormalizeScalarChannel(
        __ubuf__ const float* xBase, __ubuf__ float* yBase,
        uint32_t L, uint32_t strideC, float eps, bool zeroWhenSdZero,
        __ubuf__ float* mSlot, __ubuf__ float* sSlot)
    {
        const float qnan = QuietNaN();
        float sum = 0.0f;
        uint32_t cnt = 0u;
        for (uint32_t t = 0u; t < L; ++t) {
            const float v = xBase[t * strideC];
            if (v == v) {
                sum += v;
                ++cnt;
            }
        }
        if (cnt == 0u) {
            *mSlot = qnan;
            *sSlot = qnan;
            for (uint32_t t = 0u; t < L; ++t) {
                yBase[t * strideC] = qnan;
            }
            return;
        }
        const float rcpN = SafeRcpU32(cnt);
        const float m = sum * rcpN;
        float sq = 0.0f;
        for (uint32_t t = 0u; t < L; ++t) {
            const float v = xBase[t * strideC];
            if (v == v) {
                const float dv = v - m;
                sq += dv * dv;
            }
        }
        const float sd = FastSqrt(sq * rcpN);
        const bool zeroInv = zeroWhenSdZero ? (sd == 0.0f) : (sd == 0.0f && eps == 0.0f);
        const float inv = zeroInv ? 0.0f : SafeRcpF32(sd + eps);
        *mSlot = m;
        *sSlot = sd;
        for (uint32_t t = 0u; t < L; ++t) {
            const float v = xBase[t * strideC];
            yBase[t * strideC] = (v == v) ? ((v - m) * inv) : qnan;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void StoreStdAndComputeInv(
        __gm__ float* sG, __ubuf__ float* sOutBuf, __ubuf__ float* sStat,
        __ubuf__ float* tmpBuf, __ubuf__ float* invBuf, __ubuf__ float* cOne,
        __ubuf__ float* cZero, __ubuf__ uint64_t* fMask, uint32_t mcN, float eps)
    {
        vadds(tmpBuf, sStat, eps, 1, 1, 1, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        StoreF32(sG, sOutBuf, mcN);
        pipe_barrier(PIPE_V);

        vdiv(invBuf, cOne, tmpBuf, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if (__builtin_expect(eps == 0.0f, 0)) {
            __ubuf__ uint8_t* maskU8 = reinterpret_cast<__ubuf__ uint8_t*>(fMask);
            vcmpv_gt(maskU8, tmpBuf, cZero, 1, 1, 1, 1, 8, 8, 8);
            set_cmpmask(cZero);
            pipe_barrier(PIPE_V);
            vsel(invBuf, invBuf, maskU8, 1, 1, 1, 1, 8, 8, 8, 1);
            pipe_barrier(PIPE_V);
        }
    }
};

}  // namespace revin_ls_v24
}  // anonymous namespace

#endif  // REVIN_NORM_COMMON_H_
