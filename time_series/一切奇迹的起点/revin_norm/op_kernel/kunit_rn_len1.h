/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_LEN1_H
#define QIJI_RN_LEN1_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ static inline void RnLen1WriteAffine(
    __ubuf__ RnLen1Ub* ub, __gm__ float* gy, uint32_t batchVal, uint32_t chVal, uint32_t total, float qnan)
{
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    for (uint32_t b = 0u; b < batchVal; ++b) {
        for (uint32_t c = 0u; c < chVal; ++c) {
            uint32_t idx = b * chVal + c;
            float v = ub->xIn[idx];
            ub->yOut[idx] = (v == v) ? ub->betaIn[c] : qnan;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
}

__aicore__ static inline void RnLen1SlowPath(
    __ubuf__ RnLen1Ub* ub, GM_ADDR betaGm, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t batchVal, uint32_t chVal, uint32_t total, uint32_t affFlag)
{
    float zeroVal = 0.0f;
    float qnan = RnQuietNanF32();
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cNan[0], qnan, 1, 1, 1, 8, 8);
    if (affFlag != 0u) {
        copy_gm_to_ubuf(
            &ub->betaIn[0], reinterpret_cast<__gm__ float*>(betaGm),
            0, 1, static_cast<uint16_t>((chVal + 7u) >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }
    uint8_t rep8 = static_cast<uint8_t>((total + 63u) >> 6);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    RnStoreAlignedOrPadF32(gm, &ub->xIn[0], total);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vcmpv_eq(&ub->mValid[0], &ub->xIn[0], &ub->xIn[0], rep8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RnSetPtrMaskOnVec(&ub->ptrBox[0], &ub->mValid[0]);
    vsel(&ub->stdOut[0], &ub->cZero[0], &ub->cNan[0], rep8, 1, 1, 1, 8, 0, 0,
         static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], total);
    if (affFlag == 0u) {
        RnStoreAlignedOrPadF32(gy, &ub->stdOut[0], total);
        return;
    }
    RnLen1WriteAffine(ub, gy, batchVal, chVal, total, qnan);
}

__aicore__ static inline void RnRunLen1(
    GM_ADDR xGm, GM_ADDR betaGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint32_t batchVal, uint32_t chVal, uint32_t affFlag)
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t total = batchVal * chVal;
    __ubuf__ RnLen1Ub* const ub = reinterpret_cast<__ubuf__ RnLen1Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);

    copy_gm_to_ubuf(&ub->xIn[0], gx, 0, 1, static_cast<uint16_t>((total + 7u) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if (__builtin_expect(total <= 64u && affFlag == 0u, 1)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vsub(&ub->stdOut[0], &ub->xIn[0], &ub->xIn[0], 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RnStoreAlignedOrPadF32(gm, &ub->xIn[0], total);
        RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], total);
        RnStoreAlignedOrPadF32(gy, &ub->stdOut[0], total);
        return;
    }
    RnLen1SlowPath(ub, betaGm, gy, gm, gs, batchVal, chVal, total, affFlag);
}

#endif

}

#endif
