/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CG_TENSOR_PRODUCT_OPP
#include "cg_tensor_product_tiling.h"
#endif

#include "cgtp_small_kernels.h"

namespace cgtp_dispatch
{
template <typename Tiling>
__aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, GM_ADDR userWs,
                           const Tiling& data)
{
    auto* pA = reinterpret_cast<__gm__ const float*>(a);
    auto* pB = reinterpret_cast<__gm__ const float*>(b);
    auto* pW = reinterpret_cast<__gm__ const float*>(w);
    auto* pPath = reinterpret_cast<__gm__ const int32_t*>(path);
    auto* pOut = reinterpret_cast<__gm__ float*>(out);
    auto* pWs = reinterpret_cast<__gm__ uint8_t*>(userWs);

    switch (data.tier)
    {
        case 0U: k_v16_s1(pA, pB, pW, pOut, data.bnWidth); break;
        case 1U: k_v16_r1_w2_1(pA, pB, pW, pPath, pOut, data.shapeTiny); break;
        case 2U: k_v16_r1_k9(pA, pB, pW, pPath, pOut, data.shapeTiny); break;
        case 3U: k_v16_soa(pA, pB, pW, pOut, static_cast<int32_t>(data.bn), data.shapeTiny); break;
        case 4U: k_v16_vbrcb(pA, pB, pW, pPath, pOut, data.bn, data.metaWide); break;
        case 5U: k_v16_cube5(pA, pB, pW, pPath, pOut, pWs, data.bn, data.metaWide); break;
        default: k_v16_general(pA, pB, pW, pPath, pOut, data.bn, data.metaWide); break;
    }
}
}  // namespace cgtp_dispatch

#ifndef CG_TENSOR_PRODUCT_OPP
extern "C" __global__ __aicore__ void cg_tensor_product_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, GM_ADDR userWs, CgTensorProductTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    cgtp_dispatch::Run(a, b, w, path, out, userWs, tiling);
}
#endif
