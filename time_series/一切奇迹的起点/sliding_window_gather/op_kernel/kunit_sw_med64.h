/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_MED64_H
#define QIJI_SW_MED64_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

__aicore__ inline void SwMed64BuildIdx(__ubuf__ int32_t* ui, int64_t w0, int64_t mine)
{
    SwFillIota64(ui, static_cast<int32_t>(w0 * 32));
    if (mine <= 1) {
        return;
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    for (int64_t sp = 1; sp < mine; sp <<= 1) {
        const int64_t tk = (mine - sp < sp) ? (mine - sp) : sp;
        int32_t delta = static_cast<int32_t>(sp * 32);
        vadds(ui + (sp << 6), ui, delta, static_cast<uint8_t>(tk), 1, 1, 8, 8);
        if (sp + tk < mine) {
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline void SwRunMed64FourCore(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    int64_t activeAiv, int64_t numWin, int64_t segE)
{
    const int64_t cid = SwLinearAivIdx();
    if (activeAiv <= 0 || cid >= activeAiv) {
        return;
    }
    const int64_t q = numWin / activeAiv;
    const int64_t r = numWin % activeAiv;
    const int64_t w0 = cid * q + (cid < r ? cid : r);
    const int64_t mine = q + (cid < r ? 1 : 0);
    if (mine <= 0) {
        return;
    }

    const int64_t winE = segE << 1;
    const uint16_t wBlk = static_cast<uint16_t>(winE >> 3);
    __ubuf__ float* ux = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(98304);

    copy_gm_to_ubuf(
        ux, gx + w0 * segE, 0, 1, static_cast<uint16_t>((mine + 1) * (segE >> 3)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    SwMed64BuildIdx(ui, w0, mine);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gi + (w0 << 6), ui, 0, 1, static_cast<uint16_t>(mine << 3), 0, 0);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(
        gy + w0 * winE, ux, 0, static_cast<uint16_t>((mine + 1) >> 1), wBlk, 0, wBlk);
    if (mine > 1) {
        copy_ubuf_to_gm(
            gy + (w0 + 1) * winE, ux + segE, 0, static_cast<uint16_t>(mine >> 1), wBlk, 0, wBlk);
    }
}

#endif

}

#endif
