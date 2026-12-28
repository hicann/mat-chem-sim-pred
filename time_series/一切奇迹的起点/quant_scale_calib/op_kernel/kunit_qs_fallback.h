/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_FALLBACK_H
#define QIJI_QS_FALLBACK_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_universal.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void QsRunFallback(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int64_t mLen, int64_t cLen, uint64_t packedModePct, uint64_t packedQRange)
{
    if (mLen <= 0 || cLen <= 0) {
        return;
    }
    int32_t mode = static_cast<int32_t>(static_cast<uint32_t>(packedModePct >> 32));
    QsFloatBits uPct;
    uPct.u = static_cast<uint32_t>(packedModePct & 0xFFFFFFFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<uint32_t>(packedQRange & 0xFFFFFFFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<uint32_t>(packedQRange >> 32));
    int64_t bid = static_cast<int64_t>(get_block_idx());
    int64_t bnum = static_cast<int64_t>(get_block_num());
    if (bnum <= 0) {
        return;
    }
    int64_t cBeg = 0;
    int64_t cEnd = cLen;
    if (cLen < 128) {
        if (bid != 0) {
            return;
        }
    } else if (bnum > 1) {
        int64_t nChunks = cLen / 64;
        cBeg = ((nChunks * bid) / bnum) * 64;
        cEnd = (bid == bnum - 1) ? cLen : (((nChunks * (bid + 1)) / bnum) * 64);
    }
    QsRunUniversalChunked(x, scale, zp, q, mLen, cLen, mode, qmin, qmax, uPct.f, cBeg, cEnd);
}

#endif

}

#endif
