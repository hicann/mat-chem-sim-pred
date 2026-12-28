/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_EXTRACT_OPP
#include "body_slice_extract_tiling.h"
#endif

#include "body_slice_common.h"
#include "body_slice_mix_tiny.h"
#include "body_slice_mix_crop.h"
#include "body_slice_aiv_1d.h"
#include "body_slice_aiv_strip.h"
#include "body_slice_aiv_mpla.h"
#include "body_slice_aiv_sdma.h"
#include "body_slice_aiv_ext.h"
#include "body_slice_cold_vec.h"
#include "body_slice_cold_rows.h"
#include "body_slice_cold_univ.h"
#include "body_slice_cold_ring.h"

namespace body_slice_dispatch
{
template <typename Tiling>
__aicore__ inline void RunMix(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const Tiling& data)
{
    auto* xU32 = reinterpret_cast<__gm__ const uint32_t*>(x);
    auto* stP = reinterpret_cast<__gm__ const int32_t*>(starts);
    auto* spP = reinterpret_cast<__gm__ const int32_t*>(steps);
    auto* yU32 = reinterpret_cast<__gm__ uint32_t*>(y);
    switch (data.kind) {
        case 1U: body_slice_detail::k_ls39b_tiny_s1_mix(xU32, stP, spP, yU32, data.a0, data.a1); break;
        case 2U: body_slice_detail::k_ls39b_tiny_1d_mix(xU32, stP, spP, yU32, data.a0, data.a1); break;
        case 3U: body_slice_detail::k_ls39b_pad_oob_mix(xU32, stP, spP, yU32, data.a0, data.a1); break;
        case 4U: body_slice_detail::k_ls39b_tiny_vol3d_mix(xU32, stP, spP, yU32, data.a0, data.a1); break;
        case 5U: body_slice_detail::k_ls39b_crop_str2_mix(xU32, stP, spP, yU32, data.a0, data.a1); break;
        default: body_slice_detail::k_ls39b_crop_b2_d64_mix(xU32, stP, spP, yU32, data.a0, data.a1); break;
    }
}

template <typename Tiling>
__aicore__ inline void RunAiv(GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const Tiling& data)
{
    auto* xU32 = reinterpret_cast<__gm__ const uint32_t*>(x);
    auto* stP = reinterpret_cast<__gm__ const int32_t*>(starts);
    auto* spP = reinterpret_cast<__gm__ const int32_t*>(steps);
    auto* yU32 = reinterpret_cast<__gm__ uint32_t*>(y);
    switch (data.kind) {
        case 7U: body_slice_detail::k_ls39b_full1d_pf(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 8U: body_slice_detail::k_ls39b_plane1d(xU32, stP, spP, yU32, data.a0, data.a1, data.a2, data.a3); break;
        case 9U: body_slice_detail::k_ls39b_row2d_crop(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 10U: body_slice_detail::k_ls39b_sdma_b1(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 11U: body_slice_detail::k_ls39b_sdma_high_or(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 12U: body_slice_detail::k_ls39b_strip_vcopy(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 13U: body_slice_detail::k_ls39b_3d_mp_la_vcopy(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 14U: body_slice_detail::k_ls39b_3d_vred_vec(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 15U: body_slice_detail::k_ls39b_3d_vcopy_wide(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        case 16U: body_slice_detail::k_ls39b_general_any(xU32, stP, spP, yU32, data.a0, data.a1, data.a2); break;
        default: body_slice_detail::k_ls39b_huge_any(xU32, stP, spP, yU32, data.b, data.d1, data.d2, data.d3,
                                                     data.s1, data.s2, data.s3, data.flags, data.padU32); break;
    }
}
}  // namespace body_slice_dispatch

#ifndef BODY_SLICE_EXTRACT_OPP
extern "C" __global__ __aicore__ void body_slice_extract_mix_kernel(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, BodySliceExtractTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    body_slice_dispatch::RunMix(x, starts, steps, y, tiling);
}

extern "C" __global__ __aicore__ void body_slice_extract_aiv_kernel(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, BodySliceExtractTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    body_slice_dispatch::RunAiv(x, starts, steps, y, tiling);
}
#endif
