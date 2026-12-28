/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_CONTIG_H
#define QIJI_SW_CONTIG_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

__aicore__ inline void SwContigEmitSecondHalf(
    __gm__ float* gy, __gm__ int32_t* gi,
    __ubuf__ float* uy1, __ubuf__ int32_t* ui0, __ubuf__ int32_t* ui1,
    int64_t cur, int64_t h1, int64_t h2)
{
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    int32_t d1 = static_cast<int32_t>(h1);
    vadds(ui1, ui0, d1, static_cast<uint8_t>((h1 + 63) >> 6), 1, 1, 8, 8);
    if (h2 > h1) {
        pipe_barrier(PIPE_V);
        int32_t d2 = static_cast<int32_t>(h1 + h1);
        vadds(ui1 + h1, ui0, d2, static_cast<uint8_t>((h2 - h1 + 63) >> 6), 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(gi + cur + h1, ui1, 0, 1, static_cast<uint16_t>(h2 >> 3), 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gy + cur + h1, uy1, 0, 1, static_cast<uint16_t>(h2 >> 3), 0, 0);
}

__aicore__ inline void SwContigTileStep(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    __ubuf__ float* uy0, __ubuf__ float* uy1,
    __ubuf__ int32_t* ui0, __ubuf__ int32_t* ui1,
    int64_t cur, int64_t tk)
{
    const int64_t u = tk >> 7;
    const int64_t h1 = (u > 1) ? ((u >> 1) << 7) : tk;
    const int64_t h2 = tk - h1;

    copy_gm_to_ubuf(uy0, gx + cur, 0, 1, static_cast<uint16_t>(h1 >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (h2 > 0) {
        copy_gm_to_ubuf(uy1, gx + cur + h1, 0, 1, static_cast<uint16_t>(h2 >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }

    SwFillIotaM64(ui0, static_cast<int32_t>(cur), static_cast<int32_t>(h1));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(gi + cur, ui0, 0, 1, static_cast<uint16_t>(h1 >> 3), 0, 0);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gy + cur, uy0, 0, 1, static_cast<uint16_t>(h1 >> 3), 0, 0);

    if (h2 > 0) {
        SwContigEmitSecondHalf(gy, gi, uy1, ui0, ui1, cur, h1, h2);
    }
}

__aicore__ inline void SwRunContig2Stg(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    int64_t activeAiv, uint64_t qrCfg)
{
    const int64_t cid = SwLinearAivIdx();
    if (activeAiv <= 0 || cid >= activeAiv) {
        return;
    }
    const int64_t qu = static_cast<int64_t>(qrCfg & 0xFFFFFFFFULL);
    const int64_t ru = static_cast<int64_t>(qrCfg >> 32);
    const int64_t nu = qu + (cid < ru ? 1 : 0);
    if (nu <= 0) {
        return;
    }

    const int64_t lo = (cid * qu + (cid < ru ? cid : ru)) << 7;
    const int64_t hi = lo + (nu << 7);
    __ubuf__ float* uy0 = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* uy1 = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ int32_t* ui0 = reinterpret_cast<__ubuf__ int32_t*>(65536);
    __ubuf__ int32_t* ui1 = reinterpret_cast<__ubuf__ int32_t*>(98304);

    for (int64_t cur = lo; cur < hi; ) {
        const int64_t tk = (hi - cur > 16256) ? 16256 : (hi - cur);
        SwContigTileStep(gx, gy, gi, uy0, uy1, ui0, ui1, cur, tk);
        cur += tk;
        if (cur < hi) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
}

#endif

}

#endif
