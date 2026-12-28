/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_FALLBACK_KERNEL_H_
#define COALESCE_FALLBACK_KERNEL_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline void gm_shell_sort(__gm__ const int32_t* src, __gm__ const int32_t* dst,
                                     __gm__ int32_t* inverse, int64_t k)
{
    for (int64_t i = 0; i < k; ++i) { inverse[i] = static_cast<int32_t>(i); }
    for (int64_t gap = k >> 1; gap > 0; gap >>= 1)
    {
        for (int64_t i = gap; i < k; ++i)
        {
            int32_t e = inverse[i];
            int32_t se = src[e];
            int32_t te = dst[e];
            int64_t j = i;
            while (j >= gap)
            {
                int32_t p = inverse[j - gap];
                if (edge_less_u32(src[p], dst[p], static_cast<uint32_t>(p),
                                  se, te, static_cast<uint32_t>(e)))
                {
                    break;
                }
                inverse[j] = p;
                j -= gap;
            }
            inverse[j] = e;
        }
    }
}

template <typename OrdPtr>
__aicore__ inline void fallback_sum_attr(__gm__ const float* attr, __gm__ float* outAttr,
                                         OrdPtr ord, int64_t i, int64_t q, int32_t g, int64_t d)
{
    int32_t e0 = ord[i];
    for (int64_t c = 0; c < d; ++c)
    {
        float acc = attr[static_cast<int64_t>(e0) * d + c];
        for (int64_t m = i + 1; m < q; ++m) { acc += attr[static_cast<int64_t>(ord[m]) * d + c]; }
        outAttr[static_cast<int64_t>(g) * d + c] = acc;
    }
}

__aicore__ inline void fallback_emit_ub(__gm__ const int32_t* src, __gm__ const int32_t* dst,
                                        __gm__ int32_t* inverse, __gm__ const float* attr,
                                        __gm__ int32_t* outSrc, __gm__ int32_t* outDst,
                                        __gm__ float* outAttr, int64_t k, int64_t d, bool hasAttr)
{
    __ubuf__ int32_t* ordUb = ub<int32_t>(0);
    for (int64_t i = 0; i < k; ++i) { ordUb[i] = inverse[i]; }
    int32_t g = 0;
    for (int64_t i = 0; i < k; )
    {
        int32_t e0 = ordUb[i];
        int32_t s0 = src[e0];
        int32_t t0 = dst[e0];
        outSrc[g] = s0;
        outDst[g] = t0;
        inverse[e0] = g;
        int64_t q = i + 1;
        while (q < k && src[ordUb[q]] == s0 && dst[ordUb[q]] == t0) { inverse[ordUb[q]] = g; ++q; }
        if (hasAttr && d > 0) { fallback_sum_attr(attr, outAttr, ordUb, i, q, g, d); }
        ++g;
        i = q;
    }
}

__aicore__ inline void fallback_emit_gm(__gm__ const int32_t* src, __gm__ const int32_t* dst,
                                        __gm__ int32_t* inverse, __gm__ const float* attr,
                                        __gm__ int32_t* outSrc, __gm__ int32_t* outDst,
                                        __gm__ float* outAttr, int64_t k, int64_t d, bool hasAttr)
{
    int32_t g = 0;
    for (int64_t i = 0; i < k; )
    {
        int32_t e0 = inverse[i];
        int32_t s0 = src[e0];
        int32_t t0 = dst[e0];
        outSrc[g] = s0;
        outDst[g] = t0;
        int64_t q = i + 1;
        while (q < k && src[inverse[q]] == s0 && dst[inverse[q]] == t0) { ++q; }
        if (hasAttr && d > 0) { fallback_sum_attr(attr, outAttr, inverse, i, q, g, d); }
        ++g;
        i = q;
    }
    for (int64_t i = 0; i < k; ++i)
    {
        int32_t sv = src[i];
        int32_t tv = dst[i];
        int32_t lo = 0;
        int32_t hi = g - 1;
        while (lo < hi)
        {
            int32_t mid = (lo + hi) >> 1;
            if (outSrc[mid] < sv || (outSrc[mid] == sv && outDst[mid] < tv)) { lo = mid + 1; }
            else { hi = mid; }
        }
        inverse[i] = lo;
    }
}

__aicore__ inline void g71c_general_fallback_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    int64_t k, int64_t kp, int64_t d, bool hasAttr)
{
    if ASCEND_IS_AIC { return; }
    if (get_block_idx() != 0 || get_subblockid() != 0 || k <= 0 || kp <= 0) { return; }
    if (kp == 1)
    {
        outSrc[0] = src[0];
        outDst[0] = dst[0];
        for (int64_t i = 0; i < k; ++i) { inverse[i] = 0; }
        if (hasAttr && d > 0)
        {
            for (int64_t c = 0; c < d; ++c)
            {
                float acc = 0.0f;
                for (int64_t i = 0; i < k; ++i) { acc += attr[i * d + c]; }
                outAttr[c] = acc;
            }
        }
        return;
    }
    gm_shell_sort(src, dst, inverse, k);
    if (k <= 16384)
    {
        fallback_emit_ub(src, dst, inverse, attr, outSrc, outDst, outAttr, k, d, hasAttr);
        return;
    }
    fallback_emit_gm(src, dst, inverse, attr, outSrc, outDst, outAttr, k, d, hasAttr);
}

}  // namespace g71c

#endif  // COALESCE_FALLBACK_KERNEL_H_
