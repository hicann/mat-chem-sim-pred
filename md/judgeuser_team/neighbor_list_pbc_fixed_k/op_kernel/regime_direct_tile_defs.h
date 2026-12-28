/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsDirectTile {

using namespace NsDirectMath;

constexpr int32_t R_S1 = 16;
constexpr int32_t T_MAX = 40;
constexpr uint32_t P_MAX = 1280U; // 20 repeats/slab

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> MakeView(const AscendC::LocalTensor<uint8_t>& root, uint32_t byteOff)
{
    return root[byteOff].ReinterpretCast<T>();
}

// UB Memory Map (zero TPipe, T_MAX=40, P_MAX=1280, BrcbSlice, 186,880 B < 187,424 B)
constexpr uint32_t OFF_BOX = 0U;
constexpr uint32_t OFF_CONST_NINF = 64U;
constexpr uint32_t OFF_CONST_M1 = 96U;
constexpr uint32_t OFF_MASK_SHIFT1 = 128U;
constexpr uint32_t OFF_MASK_DEINT = 192U;
constexpr uint32_t OFF_PWH = 384U;
constexpr uint32_t OFF_PWL = 1920U;
constexpr uint32_t OFF_W = 3456U;
constexpr uint32_t OFF_BRCB_PWH = 4992U;
constexpr uint32_t OFF_BRCB_W = 9600U;
constexpr uint32_t BRCB_AXIS_BYTES = 1536U;
constexpr uint32_t OFF_IDX_RAMP = 14208U;
constexpr uint32_t OFF_FINAL_MASK = 14720U;
constexpr uint32_t OFF_MASK_VALID = 16000U;
constexpr uint32_t OFF_MASK_SURV = 16256U;
constexpr uint32_t OFF_MASK_NEAR = 16512U;
constexpr uint32_t OFF_MASK_KW = 16768U;
constexpr uint32_t OFF_MASK_FLAG = OFF_MASK_VALID;
constexpr uint32_t OFF_AUX_MASK = 17024U;
constexpr uint32_t OFF_AUX_MASK2 = 17280U;
constexpr uint32_t OFF_OUT_IDX = 17536U;
constexpr uint32_t OFF_OUT_DIST = 27776U;
constexpr uint32_t OFF_OUT_NUM = 38016U;
constexpr uint32_t OFF_WS_BASE = 38400U;
constexpr uint32_t WS_STRIDE = 5120U;
constexpr uint32_t TOTAL_UB_BYTES = OFF_WS_BASE + 29U * WS_STRIDE; // 186,880 B
constexpr uint32_t OFF_POS_RAW = OFF_WS_BASE;
constexpr uint32_t OFF_REDUCE_TMP = OFF_WS_BASE + 1536U;

__aicore__ inline uint32_t WsOff(uint32_t slab)
{
    return OFF_WS_BASE + slab * WS_STRIDE;
}

__aicore__ inline void VecMatMul3(
    __ubuf__ float* outA[3], __ubuf__ float* inA[3],
    __ubuf__ float* u0, __ubuf__ float* u1, __ubuf__ float* u2,
    float* M, bool isOrtho, bool isUpperZero, uint8_t rep)
{
    VecMatMul3Ptrs(outA, inA, u0, u1, u2, M, isOrtho, isUpperZero, rep);
}

struct BoxMeta {
    float B[9];
    float inv32[9];
    float maxB;
    float rc2_hi;
    float rc2_lo;
    float r_hi2;
    float r_lo2;
    float tie_d2_eps;
    bool isOrtho;
    bool isUpperZero;
    bool noWrap;
    bool pwlAllZero;
    bool batchForceDS;
};

struct DsQueue {
    int32_t nDS;
    uint32_t totalDS;
    uint32_t brcbBase;
    uint8_t brcbReps;
    uint8_t rows[T_MAX];
    uint8_t globalI[T_MAX];
    uint8_t M[T_MAX];
    uint8_t ma[T_MAX];
    uint16_t off[T_MAX];
};

} // namespace NsDirectTile
