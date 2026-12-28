/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_ZERO_H
#define QIJI_BP_KUNIT_ZERO_H

#include "kunit_bp_types.h"

namespace qiji_bp_dev {

__aicore__ __attribute__((always_inline)) inline void BpRunZeroTiny(
    __gm__ int32_t* __restrict__ invGm, uint32_t byteCnt)
{
#ifdef __DAV_C220_VEC__
    if (BpGetWorkerId() == 0 && byteCnt > 0u) {
        __ubuf__ uint32_t* buf = reinterpret_cast<__ubuf__ uint32_t*>(0);
        uint32_t fillVal = 0xFFFFFFFFu;
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(buf, fillVal, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(
            invGm, reinterpret_cast<__ubuf__ int32_t*>(buf), 0, 1, byteCnt, 0, 0, 0, 0);
    }
#else
    (void)invGm;
    (void)byteCnt;
#endif
}

__aicore__ __attribute__((always_inline)) inline void BpRunZeroWide(
    __gm__ int32_t* __restrict__ invGm, int64_t bsz, int64_t workers)
{
#ifdef __DAV_C220_VEC__
    const int64_t nwk = BpGetWorkerCount(workers);
    const int64_t wid = BpGetWorkerId();
    if (nwk <= 0 || wid >= nwk || bsz <= 0) {
        return;
    }
    constexpr int64_t kSeg = 4096LL;
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
    const int64_t chunk = (((bsz + nwk - 1) / nwk) + 15) & ~15LL;
    const int64_t lo = wid * chunk;
    const int64_t hi = (lo + chunk > bsz) ? bsz : (lo + chunk);
    if (lo >= hi) {
        return;
    }
    const int64_t seed = (hi - lo < kSeg) ? (hi - lo) : kSeg;
    uint32_t fillVal = 0xFFFFFFFFu;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(ui), fillVal,
               static_cast<uint8_t>((seed + 63) >> 6), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    int64_t pos = lo;
    while (pos < hi) {
        const int64_t take = (hi - pos < kSeg) ? (hi - pos) : kSeg;
        copy_ubuf_to_gm_align_b32(
            invGm + pos, ui, 0, 1, static_cast<uint32_t>(take * 4), 0, 0, 0, 0);
        pos += kSeg;
    }
#else
    (void)invGm;
    (void)bsz;
    (void)workers;
#endif
}

}

#endif
