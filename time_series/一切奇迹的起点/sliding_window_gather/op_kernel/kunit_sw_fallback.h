/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_FALLBACK_H
#define QIJI_SW_FALLBACK_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

template <typename DataT>
__aicore__ inline void SwRunScalarFallback(
    int64_t activeAiv,
    __gm__ DataT* gx, __gm__ DataT* gy, __gm__ int32_t* gi,
    int64_t numWin, int64_t dimC, int64_t winSz, int64_t stSz, int64_t dlSz)
{
    const int64_t cid = SwLinearAivIdx();
    if (activeAiv <= 0 || winSz <= 0 || cid < 0 || cid >= activeAiv) {
        return;
    }
    const int64_t totR = numWin * winSz;
    const int64_t chunk = (((totR + activeAiv - 1) / activeAiv + 63) >> 6) << 6;
    const int64_t lo = cid * chunk;
    const int64_t hi = (lo + chunk < totR) ? (lo + chunk) : totR;
    for (int64_t r = lo; r < hi; ++r) {
        const int64_t wi = r / winSz;
        const int64_t ti = r - wi * winSz;
        const int64_t sr = wi * stSz + ti * dlSz;
        gi[r] = static_cast<int32_t>(sr);
        const int64_t db = r * dimC;
        const int64_t sb = sr * dimC;
        for (int64_t c = 0; c < dimC; ++c) {
            gy[db + c] = gx[sb + c];
        }
    }
}

__aicore__ inline void SwRunFallbackF32(
    int64_t activeAiv,
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    int64_t numWin, int64_t dimC, int64_t winSz, int64_t stSz, int64_t dlSz)
{
    SwRunScalarFallback<float>(activeAiv, gx, gy, gi, numWin, dimC, winSz, stSz, dlSz);
}

__aicore__ inline void SwRunFallbackF16(
    int64_t activeAiv,
    __gm__ uint16_t* gx, __gm__ uint16_t* gy, __gm__ int32_t* gi,
    int64_t numWin, int64_t dimC, int64_t winSz, int64_t stSz, int64_t dlSz)
{
    SwRunScalarFallback<uint16_t>(activeAiv, gx, gy, gi, numWin, dimC, winSz, stSz, dlSz);
}

#endif

}

#endif
