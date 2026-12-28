/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_MIX_CPY_SP8_H
#define QIJI_SW_MIX_CPY_SP8_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

__aicore__ inline void SwMixCpyData(
    __gm__ float* gx, __gm__ float* gy, uint32_t yBytes, bool ym32)
{
    __ubuf__ float* uy = reinterpret_cast<__ubuf__ float*>(0);
    const uint16_t yBlk = static_cast<uint16_t>((yBytes + 31u) >> 5);
    copy_gm_to_ubuf(uy, gx, 0, 1, yBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (ym32) {
        copy_ubuf_to_gm(gy, uy, 0, 1, yBlk, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(gy, uy, 0, 1, yBytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void SwMixCpyIndex(
    __gm__ int32_t* gi, uint32_t iBytes, int32_t numPairs, bool im32)
{
    __ubuf__ uint64_t* ui = reinterpret_cast<__ubuf__ uint64_t*>(0);
    uint64_t cur = 0x0000000100000000ULL;
    for (int32_t k = 0; k < numPairs; ++k) {
        ui[k] = cur;
        cur += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    __ubuf__ int32_t* ui32 = reinterpret_cast<__ubuf__ int32_t*>(0);
    if (im32) {
        copy_ubuf_to_gm(gi, ui32, 0, 1, static_cast<uint16_t>(iBytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(gi, ui32, 0, 1, iBytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void SwRunMixCpy(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi, uint64_t cfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    const uint32_t yBytes = static_cast<uint32_t>(cfg & 0xFFFFu);
    const uint32_t iBytes = static_cast<uint32_t>((cfg >> 16) & 0xFFFFu);
    const int32_t numPairs = static_cast<int32_t>((cfg >> 32) & 0xFFFFu);
    const bool ym32 = ((cfg >> 48) & 1ULL) != 0ULL;
    const bool im32 = ((cfg >> 49) & 1ULL) != 0ULL;
    if (get_subblockid() == 0) {
        SwMixCpyData(gx, gy, yBytes, ym32);
    } else {
        SwMixCpyIndex(gi, iBytes, numPairs, im32);
    }
}

__aicore__ inline void SwMixSp8Data(
    __gm__ float* gx, __gm__ float* gy, int32_t numWin, uint16_t inBlk, uint8_t bstep)
{
    __ubuf__ uint16_t* us = reinterpret_cast<__ubuf__ uint16_t*>(0);
    __ubuf__ uint16_t* uo = reinterpret_cast<__ubuf__ uint16_t*>(16448);
    copy_gm_to_ubuf(us, reinterpret_cast<__gm__ uint16_t*>(gx), 0, 1, inBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    const uint8_t repStride = static_cast<uint8_t>(bstep << 3);
    vor(uo, us, us, static_cast<uint8_t>((numWin + 7) >> 3), 1, bstep, bstep, 8, repStride, repStride);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ uint16_t*>(gy), uo, 0, 1, static_cast<uint16_t>(numWin), 0, 0);
}

__aicore__ inline void SwMixSp8Index(__gm__ int32_t* gi, int32_t numWin, int32_t stSz)
{
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ uint64_t* i64 = reinterpret_cast<__ubuf__ uint64_t*>(0);
    i64[0] = 0x0000000100000000ULL;
    i64[1] = 0x0000000300000002ULL;
    i64[2] = 0x0000000500000004ULL;
    i64[3] = 0x0000000700000006ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int32_t s1 = stSz;
    int32_t s2 = stSz << 1;
    int32_t s4 = stSz << 2;
    int32_t s8 = stSz << 3;
    int32_t s16 = stSz << 4;
    int32_t s32 = stSz << 5;
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vadds(ui + 8, ui, s1, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(ui + 16, ui, s2, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(ui + 32, ui, s4, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    vadds(ui + 64, ui, s8, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(ui + 128, ui, s16, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(ui + 256, ui, s32, 4, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gi, ui, 0, 1, static_cast<uint16_t>(numWin), 0, 0);
}

__aicore__ inline void SwRunMixSp8(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi, uint64_t cfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    const int32_t numWin = static_cast<int32_t>(cfg & 0xFFFFu);
    const uint16_t inBlk = static_cast<uint16_t>((cfg >> 16) & 0xFFFFu);
    const uint8_t bstep = static_cast<uint8_t>((cfg >> 32) & 0xFFu);
    const int32_t stSz = static_cast<int32_t>(cfg >> 40);
    if (get_subblockid() == 0) {
        SwMixSp8Data(gx, gy, numWin, inBlk, bstep);
    } else {
        SwMixSp8Index(gi, numWin, stSz);
    }
}

#endif

}

#endif
