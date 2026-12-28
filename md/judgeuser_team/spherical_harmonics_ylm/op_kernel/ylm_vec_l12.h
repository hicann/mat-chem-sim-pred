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

#include "ylm_common.h"

namespace NsSphericalHarmonicsYlm {

constexpr uint32_t kL12M3 = 0U;
constexpr uint32_t kL12Out = 512U;
constexpr uint32_t kL12In = 10240U;
constexpr uint32_t kL12S1 = 13568U;
constexpr uint32_t kL12Slot = 14336U;
#define CL12(i) (kL12Slot + ((i) << 10U))

__aicore__ inline void VecL12ComputeTile(uint8_t reps, uint32_t isL2)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<2U>::val;
    MulR(CL12(9U), CL12(0U), CL12(0U), reps);
    MulR(CL12(10U), CL12(1U), CL12(1U), reps);
    MulR(CL12(11U), CL12(2U), CL12(2U), reps);
    pipe_barrier(PIPE_V);
    AddR(CL12(9U), CL12(9U), CL12(10U), reps);
    AddsR(CL12(11U), CL12(11U), 1.0e-30f, reps);
    pipe_barrier(PIPE_V);
    AddR(CL12(9U), CL12(9U), CL12(11U), reps);
    pipe_barrier(PIPE_V);
    SqrtR(CL12(9U), CL12(9U), reps);
    pipe_barrier(PIPE_V);
    DivBrcR(CL12(9U), kL12S1, CL12(9U), reps);
    pipe_barrier(PIPE_V);
    MulR(CL12(3U), CL12(0U), CL12(9U), reps);
    MulR(CL12(1U), CL12(1U), CL12(9U), reps);
    MulR(CL12(2U), CL12(2U), CL12(9U), reps);
    pipe_barrier(PIPE_V);
    if (!isL2) {
        return;
    }
    MulR(CL12(9U), CL12(3U), CL12(3U), reps);
    MulR(CL12(10U), CL12(1U), CL12(1U), reps);
    MulR(CL12(11U), CL12(2U), CL12(2U), reps);
    MulR(CL12(4U), CL12(3U), CL12(1U), reps);
    MulsR(CL12(0U), CL12(2U), cf.sc[2][1][1], reps);
    pipe_barrier(PIPE_V);
    MulR(CL12(5U), CL12(0U), CL12(1U), reps);
    MulR(CL12(7U), CL12(0U), CL12(3U), reps);
    MulsR(CL12(4U), CL12(4U), 2.0f * cf.sc[2][2][0], reps);
    MulsR(CL12(6U), CL12(11U), cf.sc[2][0][2], reps);
    SubR(CL12(8U), CL12(9U), CL12(10U), reps);
    pipe_barrier(PIPE_V);
    AddsR(CL12(6U), CL12(6U), cf.sc[2][0][0], reps);
    MulsR(CL12(8U), CL12(8U), cf.sc[2][2][0], reps);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void VecL12PackTile(uint32_t cur, uint32_t isL2)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<2U>::val;
    const float y00 = cf.sc[0][0][0];
    __ubuf__ float* const outF = UbF32(kL12Out);
    const __ubuf__ float* const y1 = UbF32(CL12(1U));
    const __ubuf__ float* const y2 = UbF32(CL12(2U));
    const __ubuf__ float* const y3 = UbF32(CL12(3U));
    if (!isL2) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < cur; ++i) {
            __ubuf__ float* const d = outF + (i << 2U);
            d[0] = y00;
            d[1] = y1[i];
            d[2] = y2[i];
            d[3] = y3[i];
        }
        return;
    }
    const __ubuf__ float* const y4 = UbF32(CL12(4U));
    const __ubuf__ float* const y5 = UbF32(CL12(5U));
    const __ubuf__ float* const y6 = UbF32(CL12(6U));
    const __ubuf__ float* const y7 = UbF32(CL12(7U));
    const __ubuf__ float* const y8 = UbF32(CL12(8U));
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < cur; ++i) {
        __ubuf__ float* const d = outF + i * 9U;
        d[0] = y00;
        d[1] = y1[i];
        d[2] = y2[i];
        d[3] = y3[i];
        d[4] = y4[i];
        d[5] = y5[i];
        d[6] = y6[i];
        d[7] = y7[i];
        d[8] = y8[i];
    }
}

__aicore__ inline void VecL12RunTile(
    GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t pos, uint32_t cur, bool isFirst, bool hasNext, uint32_t isL2)
{
    const uint32_t chCnt = isL2 ? 9U : 4U;
    const uint32_t curRound = (cur + 63U) & ~63U;
    const uint8_t reps = static_cast<uint8_t>(curRound >> 6U);
    if (!isFirst) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
    RawLoadF32(kL12In, directionGm, static_cast<uint64_t>(pos) * 3ULL, cur * 3U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (cur < curRound) {
        DupR(CL12(0U), 1.0f, reps);
        DupR(CL12(1U), 1.0f, reps);
        DupR(CL12(2U), 1.0f, reps);
        pipe_barrier(PIPE_V);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    UnpackXYZMask3(CL12(0U), CL12(1U), CL12(2U), kL12In, kL12M3, cur);
    VecL12ComputeTile(reps, isL2);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    if (!isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
    VecL12PackTile(cur, isL2);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    RawStoreF32(ylmGm, static_cast<uint64_t>(pos) * chCnt, kL12Out, cur * chCnt);
    if (hasNext) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }
}

__aicore__ inline void EvalVecL12Compact(
    GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8, uint32_t isL2)
{
    uint32_t dirBegin = 0U, dirEnd = 0U;
    if (!SplitDirsFast(totalDirs, baseB8, remB8, dirBegin, dirEnd)) {
        return;
    }
    constexpr uint32_t kTile = 256U;
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<2U>::val;
    BuildMask3Small(kL12M3);
    DupR(kL12S1, cf.s1, 1U);
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t pos = dirBegin; pos < dirEnd; pos += kTile) {
        const uint32_t rem = dirEnd - pos;
        VecL12RunTile(directionGm, ylmGm, pos, (rem < kTile) ? rem : kTile, pos == dirBegin, rem > kTile, isL2);
    }
}

#undef CL12

}  // namespace NsSphericalHarmonicsYlm
