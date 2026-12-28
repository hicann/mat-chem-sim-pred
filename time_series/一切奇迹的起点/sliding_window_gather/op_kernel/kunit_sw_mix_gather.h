/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_MIX_GATHER_H
#define QIJI_SW_MIX_GATHER_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

__aicore__ inline void SwMixG1dData(
    __gm__ float* gx, __gm__ float* gy,
    uint16_t inBlk, uint32_t outBytes, int32_t numWin, int32_t winSz, int32_t stSz, int32_t dlSz)
{
    __ubuf__ float* ux = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ uint32_t* uo = reinterpret_cast<__ubuf__ uint32_t*>(32768);
    __ubuf__ uint32_t* uy = reinterpret_cast<__ubuf__ uint32_t*>(33088);
    copy_gm_to_ubuf(ux, gx, 0, 1, inBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t pos = 0;
    int32_t rb = 0;
    const int32_t sb = stSz << 2;
    const int32_t db = dlSz << 2;
    for (int32_t wi = 0; wi < numWin; ++wi) {
        int32_t cur = rb;
        for (int32_t ti = 0; ti < winSz; ++ti) {
            uo[pos++] = static_cast<uint32_t>(cur);
            cur += db;
        }
        rb += sb;
    }
    for (int32_t pad = pos; pad < 64; ++pad) {
        uo[pad] = 0u;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(0ULL, (pos >= 64) ? ~0ULL : ((1ULL << pos) - 1ULL));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(uy, uo, 0u, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(gy, reinterpret_cast<__ubuf__ float*>(uy), 0, 1, outBytes, 0, 0, 0, 0);
}

__aicore__ inline void SwMixG1dIndex(
    __gm__ int32_t* gi, uint32_t outBytes, int32_t numWin, int32_t winSz, int32_t stSz, int32_t dlSz)
{
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
    int32_t pos = 0;
    int32_t rb = 0;
    for (int32_t wi = 0; wi < numWin; ++wi) {
        int32_t cur = rb;
        for (int32_t ti = 0; ti < winSz; ++ti) {
            ui[pos++] = cur;
            cur += dlSz;
        }
        rb += stSz;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(gi, ui, 0, 1, outBytes, 0, 0, 0, 0);
}

__aicore__ inline void SwRunMixG1d(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi, uint64_t dimCfg, uint64_t stepCfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    const uint16_t inBlk = static_cast<uint16_t>(dimCfg & 0xFFFFu);
    const uint32_t outBytes = static_cast<uint32_t>(static_cast<uint16_t>(dimCfg >> 16));
    const int32_t numWin = static_cast<int32_t>(static_cast<uint16_t>(dimCfg >> 32));
    const int32_t winSz = static_cast<int32_t>(static_cast<uint16_t>(dimCfg >> 48));
    const int32_t stSz = static_cast<int32_t>(stepCfg);
    const int32_t dlSz = static_cast<int32_t>(stepCfg >> 32);
    if (get_subblockid() == 0) {
        SwMixG1dData(gx, gy, inBlk, outBytes, numWin, winSz, stSz, dlSz);
    } else {
        SwMixG1dIndex(gi, outBytes, numWin, winSz, stSz, dlSz);
    }
}

__aicore__ inline void SwMixG2dData(
    __gm__ float* gx, __gm__ float* gy, uint16_t inBlk, uint16_t outBlk, uint32_t stU)
{
    __ubuf__ float* ux = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ uint64_t* o64 = reinterpret_cast<__ubuf__ uint64_t*>(16384);
    __ubuf__ uint32_t* uy = reinterpret_cast<__ubuf__ uint32_t*>(17472);
    copy_gm_to_ubuf(ux, gx, 0, 1, inBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t bs = stU << 3;
    const uint64_t bs64 = static_cast<uint64_t>(bs) | (static_cast<uint64_t>(bs) << 32);
    uint64_t a0 = 0x0000000400000000ULL;
    uint64_t a1 = 0x0000000C00000008ULL;
    uint64_t a2 = 0x0000001400000010ULL;
    uint64_t a3 = 0x0000001C00000018ULL;
    for (int32_t w = 0; w < 16; ++w) {
        o64[w * 4 + 0] = a0;
        o64[w * 4 + 1] = a1;
        o64[w * 4 + 2] = a2;
        o64[w * 4 + 3] = a3;
        a0 += bs64;
        a1 += bs64;
        a2 += bs64;
        a3 += bs64;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(uy, reinterpret_cast<__ubuf__ uint32_t*>(o64), 0u, 8, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gy, reinterpret_cast<__ubuf__ float*>(uy), 0, 1, outBlk, 0, 0);
}

__aicore__ inline void SwMixG2dIndex(
    __gm__ int32_t* gi, uint16_t outBlk, uint32_t iBytes, uint32_t stU)
{
    __ubuf__ uint64_t* i64 = reinterpret_cast<__ubuf__ uint64_t*>(0);
    const uint64_t s64 = static_cast<uint64_t>(stU) | (static_cast<uint64_t>(stU) << 32);
    uint64_t p0 = 0x0000000100000000ULL;
    uint64_t p1 = 0x0000000300000002ULL;
    const int32_t numWin = static_cast<int32_t>(outBlk);
    for (int32_t w = 0; w < numWin; ++w) {
        i64[w * 2 + 0] = p0;
        i64[w * 2 + 1] = p1;
        p0 += s64;
        p1 += s64;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        gi, reinterpret_cast<__ubuf__ int32_t*>(i64), 0, 1, iBytes, 0, 0, 0, 0);
}

__aicore__ inline void SwRunMixG2dW4(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi, uint64_t cfg)
{
    if (get_block_idx() != 0) {
        return;
    }
    const uint16_t inBlk = static_cast<uint16_t>(cfg & 0xFFFFu);
    const uint16_t outBlk = static_cast<uint16_t>((cfg >> 16) & 0xFFFFu);
    const uint32_t iBytes = static_cast<uint32_t>((cfg >> 32) & 0xFFFFu);
    const uint32_t stU = static_cast<uint32_t>(cfg >> 48);
    if (get_subblockid() == 0) {
        SwMixG2dData(gx, gy, inBlk, outBlk, stU);
    } else {
        SwMixG2dIndex(gi, outBlk, iBytes, stU);
    }
}

#endif

}

#endif
