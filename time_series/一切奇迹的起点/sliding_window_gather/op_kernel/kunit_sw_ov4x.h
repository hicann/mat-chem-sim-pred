/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_OV4X_H
#define QIJI_SW_OV4X_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

__aicore__ inline void SwOv4xPreload(
    __gm__ float* gx, __gm__ int32_t* gi,
    __ubuf__ int32_t* uIn[2], __ubuf__ int32_t* uIdx[2],
    int64_t w0, int64_t w1)
{
    const int64_t b0 = (w1 - w0 < 8) ? (w1 - w0) : 8;
    copy_gm_to_ubuf(
        reinterpret_cast<__ubuf__ float*>(uIn[0]), gx + (w0 << 8),
        0, 1, static_cast<uint16_t>((b0 + 3) << 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (w0 + b0 < w1) {
        const int64_t b1 = (w1 - (w0 + b0) < 8) ? (w1 - (w0 + b0)) : 8;
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ float*>(uIn[1]), gx + ((w0 + b0) << 8),
            0, 1, static_cast<uint16_t>((b1 + 3) << 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    SwFillIotaM64(uIdx[0], static_cast<int32_t>(w0 << 8), 1024);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    int32_t d256 = 256;
    int32_t d512 = 512;
    int32_t d1024 = 1024;
    vadds(uIdx[0] + 1024, uIdx[0], d256, 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(uIdx[0] + 2048, uIdx[0], d512, 32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(uIdx[0] + 4096, uIdx[0], d1024, 64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(gi + (w0 << 10), uIdx[0], 0, 1, static_cast<uint16_t>(b0 << 7), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
}

__aicore__ inline void SwOv4xTileStep(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    __ubuf__ int32_t* uIn[2], __ubuf__ int32_t* uOut[2], __ubuf__ int32_t* uIdx[2],
    int64_t w0, int64_t w1, int64_t cur, int64_t tk, int32_t pg)
{
    const event_t ye = (pg != 0) ? EVENT_ID1 : EVENT_ID0;
    const event_t ie = (pg != 0) ? EVENT_ID3 : EVENT_ID2;
    if (cur > w0) {
        wait_flag(PIPE_MTE3, PIPE_V, ie);
        int32_t d2048 = 2048;
        vadds(uIdx[pg], uIdx[pg ^ 1], d2048, 128, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ie);
        wait_flag(PIPE_V, PIPE_MTE3, ie);
        copy_ubuf_to_gm(gi + (cur << 10), uIdx[pg], 0, 1, static_cast<uint16_t>(tk << 7), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, ie);
    }

    wait_flag(PIPE_MTE2, PIPE_V, ye);
    wait_flag(PIPE_MTE3, PIPE_V, ye);
    int32_t zeroBias = 0;
    for (int64_t j = 0; j < tk; ++j) {
        vadds(uOut[pg] + (j << 10), uIn[pg] + (j << 8), zeroBias, 16, 1, 1, 8, 8);
    }
    if (cur + 16 < w1) {
        set_flag(PIPE_V, PIPE_MTE2, ye);
        wait_flag(PIPE_V, PIPE_MTE2, ye);
        const int64_t nx = (w1 - (cur + 16) < 8) ? (w1 - (cur + 16)) : 8;
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ float*>(uIn[pg]), gx + ((cur + 16) << 8),
            0, 1, static_cast<uint16_t>((nx + 3) << 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ye);
    }
    set_flag(PIPE_V, PIPE_MTE3, ye);
    wait_flag(PIPE_V, PIPE_MTE3, ye);
    copy_ubuf_to_gm(
        gy + (cur << 10), reinterpret_cast<__ubuf__ float*>(uOut[pg]),
        0, 1, static_cast<uint16_t>(tk << 7), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, ye);
}

__aicore__ inline void SwRunOv4xDbuf8(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    int64_t activeAiv, int64_t numWin)
{
    const int64_t vid = SwLinearAivIdx();
    if (activeAiv <= 0 || vid >= activeAiv) {
        return;
    }
    const int64_t q = numWin / activeAiv;
    const int64_t r = numWin % activeAiv;
    const int64_t w0 = vid * q + (vid < r ? vid : r);
    const int64_t w1 = w0 + q + (vid < r ? 1 : 0);
    if (w0 >= w1) {
        return;
    }

    __ubuf__ int32_t* uIn[2] = {
        reinterpret_cast<__ubuf__ int32_t*>(0),
        reinterpret_cast<__ubuf__ int32_t*>(12288)
    };
    __ubuf__ int32_t* uOut[2] = {
        reinterpret_cast<__ubuf__ int32_t*>(24576),
        reinterpret_cast<__ubuf__ int32_t*>(57344)
    };
    __ubuf__ int32_t* uIdx[2] = {
        reinterpret_cast<__ubuf__ int32_t*>(90112),
        reinterpret_cast<__ubuf__ int32_t*>(122880)
    };

    SwOv4xPreload(gx, gi, uIn, uIdx, w0, w1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    int32_t pg = 0;
    for (int64_t cur = w0; cur < w1; ) {
        const int64_t tk = (w1 - cur < 8) ? (w1 - cur) : 8;
        SwOv4xTileStep(gx, gy, gi, uIn, uOut, uIdx, w0, w1, cur, tk, pg);
        cur += tk;
        pg ^= 1;
    }

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

#endif

}

#endif
