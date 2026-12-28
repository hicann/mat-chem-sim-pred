/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_YLM_KERNEL_H
#define QIJI_SH_YLM_KERNEL_H

#include "kunit_sh_df_const.h"
#include "kunit_sh_dma_util.h"
#include "kunit_sh_scalar_eval.h"
#include "kunit_sh_vec_poly.h"
#include "kunit_sh_tiny_vg.h"
#include "kunit_sh_l3_linpp.h"
#include "kunit_sh_l4_ovl768.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void DispatchShLowOrder(
    __gm__ const float* dPtr, __gm__ float* oPtr,
    int64_t totalPoints, int64_t chunkPoints, int32_t pathKind) {
    if (pathKind == SH_KPATH_L0_ONE) {
        ShRunL0One(oPtr);
    } else if (pathKind == SH_KPATH_L0_VEC) {
        ShRunL0Vec(oPtr, totalPoints, chunkPoints);
    } else if (pathKind == SH_KPATH_L1_ONE) {
        ShRunL1One(dPtr, oPtr);
    } else if (pathKind == SH_KPATH_L1_TINY21) {
        ShRunL1Tiny21(dPtr, oPtr, totalPoints);
    } else if (pathKind == SH_KPATH_L1_VG64) {
        ShRunL1Vg64(dPtr, oPtr, totalPoints, chunkPoints);
    } else if (pathKind == SH_KPATH_L1_MC_UB) {
        ShRunMcUb<1>(dPtr, oPtr, totalPoints, chunkPoints);
    } else if (pathKind == SH_KPATH_L2_SMALL1B) {
        ShRunSmall1b<2>(dPtr, oPtr, totalPoints);
    } else if (pathKind == SH_KPATH_L2_TINY21) {
        ShRunL2Tiny21(dPtr, oPtr, totalPoints);
    } else if (pathKind == SH_KPATH_L2_MC_UB) {
        ShRunMcUb<2>(dPtr, oPtr, totalPoints, chunkPoints);
    }
}

__aicore__ inline void DispatchShHighOrder(
    __gm__ const float* dPtr, __gm__ float* oPtr,
    int64_t totalPoints, int64_t chunkPoints, int32_t pathKind) {
    if (pathKind == SH_KPATH_L3_SMALL1B) {
        ShRunSmall1b<3>(dPtr, oPtr, totalPoints);
    } else if (pathKind == SH_KPATH_L3_TINY21) {
        ShRunL3Tiny21(dPtr, oPtr, totalPoints);
    } else if (pathKind == SH_KPATH_L3_VG64) {
        ShRunL3Vg64(dPtr, oPtr, totalPoints, chunkPoints);
    } else if (pathKind == SH_KPATH_L3_VN_LIN_PP) {
        ShRunL3VnLinPp<896, 24, 64>(dPtr, oPtr, totalPoints, chunkPoints);
    } else if (pathKind == SH_KPATH_L4_SMALL1B) {
        ShRunSmall1b<4>(dPtr, oPtr, totalPoints);
    } else if (pathKind == SH_KPATH_L4_VG64) {
        ShRunL4Vg64(dPtr, oPtr, totalPoints, chunkPoints);
    } else if (pathKind == SH_KPATH_L4_OVL768) {
        ShRunL4Ovl768Vld4(dPtr, oPtr, totalPoints, chunkPoints);
    }
}

#endif

__aicore__ inline void DispatchShYlmKernel(
    GM_ADDR direction, GM_ADDR ylm,
    int64_t totalPoints, int64_t chunkPoints,
    int32_t lmax, int32_t pathKind) {
#ifndef __DAV_C220_CUBE__
    if (direction == nullptr || ylm == nullptr || totalPoints <= 0) {
        return;
    }
    if (lmax < 0 || lmax > 4) {
        return;
    }
    __gm__ const float* dPtr = reinterpret_cast<__gm__ const float*>(direction);
    __gm__ float* oPtr = reinterpret_cast<__gm__ float*>(ylm);
    if (pathKind <= SH_KPATH_L2_MC_UB) {
        DispatchShLowOrder(dPtr, oPtr, totalPoints, chunkPoints, pathKind);
    } else {
        DispatchShHighOrder(dPtr, oPtr, totalPoints, chunkPoints, pathKind);
    }
#else
    (void)direction;
    (void)ylm;
    (void)totalPoints;
    (void)chunkPoints;
    (void)lmax;
    (void)pathKind;
#endif
}

}

#ifndef QIJI_SH_OPP_ENTRY
extern "C" __global__ __aicore__ void spherical_harmonics_ylm_kernel(
    GM_ADDR direction, GM_ADDR ylm,
    int64_t totalPoints, int64_t chunkPoints,
    int32_t lmax, int32_t pathKind) {
#ifdef KERNEL_TASK_TYPE_DEFAULT
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    qiji_sh_ylm::DispatchShYlmKernel(
        direction, ylm, totalPoints, chunkPoints, lmax, pathKind);
}
#endif

#endif
