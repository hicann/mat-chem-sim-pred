/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"
#ifndef EDGE_INDEX_COALESCE_OPP
#include "edge_index_coalesce_tiling.h"
#endif

#include "coalesce_sort_utils.h"
#include "coalesce_emit_utils.h"
#include "coalesce_small_kernels.h"
#include "coalesce_fallback_kernel.h"
#include "coalesce_unique_kernels.h"
#include "coalesce_local_kernels.h"
#include "coalesce_wide_pairs.h"
#include "coalesce_wide_gen.h"
#include "coalesce_k2048.h"

namespace coalesce_dispatch
{
template <typename Tiling>
__aicore__ inline void Run(GM_ADDR src, GM_ADDR dst, GM_ADDR attr,
                           GM_ADDR outSrc, GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
                           const Tiling& data)
{
    auto* pSrc = reinterpret_cast<__gm__ const int32_t*>(src);
    auto* pDst = reinterpret_cast<__gm__ const int32_t*>(dst);
    auto* pAttr = reinterpret_cast<__gm__ const float*>(attr);
    auto* pOutSrc = reinterpret_cast<__gm__ int32_t*>(outSrc);
    auto* pOutDst = reinterpret_cast<__gm__ int32_t*>(outDst);
    auto* pOutAttr = reinterpret_cast<__gm__ float*>(outAttr);
    auto* pInv = reinterpret_cast<__gm__ int32_t*>(inverse);

    switch (data.kind)
    {
        case 1U: g71c::g71c_tiny_k3_1b(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 2U: g71c::g71c_kp1_d8_1b(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 3U: g71c::g71c_kp1_d4_1b(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.k32); break;
        case 4U: g71c::g71c_unique_d8_2b_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 5U: g71c::g71c_unique_d4_2b_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 6U: g71c::g71c_local_lowm_d8_2b_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 7U: g71c::g71c_local_pairs_d16_2b_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 8U: g71c::g71c_wide_pairs_d256_5b_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 9U: g71c::g71c_wide_gen_d256_5b_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta); break;
        case 10U:
            g71c::g71c_k2048_pairs_d32_mix7_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr, data.meta);
            break;
        default:
            g71c::g71c_general_fallback_k(pSrc, pDst, pInv, pAttr, pOutSrc, pOutDst, pOutAttr,
                                          data.k, data.kp, data.d, true);
            break;
    }
}
}  // namespace coalesce_dispatch

#ifndef EDGE_INDEX_COALESCE_OPP
extern "C" __global__ __aicore__ void edge_index_coalesce_kernel(
    GM_ADDR src, GM_ADDR dst, GM_ADDR attr,
    GM_ADDR outSrc, GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
    EdgeIndexCoalesceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    coalesce_dispatch::Run(src, dst, attr, outSrc, outDst, outAttr, inverse, tiling);
}
#endif
