/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_DISPATCH_H
#define QIJI_QS_DISPATCH_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_tiny1ch.h"
#include "kunit_qs_tinysym.h"
#include "kunit_qs_tinyasym.h"
#include "kunit_qs_pct_top2.h"
#include "kunit_qs_pct_topk4.h"
#include "kunit_qs_wide128.h"
#include "kunit_qs_largem_p2.h"
#include "kunit_qs_fallback.h"

namespace qiji_qs_dev {

static constexpr int32_t QS_DEV_ROUTE_TINY_1CH = 0;
static constexpr int32_t QS_DEV_ROUTE_TINY_SYM = 1;
static constexpr int32_t QS_DEV_ROUTE_TINY_ASYM = 2;
static constexpr int32_t QS_DEV_ROUTE_PCT_TOP2 = 3;
static constexpr int32_t QS_DEV_ROUTE_PCT_TOPK4 = 4;
static constexpr int32_t QS_DEV_ROUTE_WIDE_128 = 5;
static constexpr int32_t QS_DEV_ROUTE_LARGE_M = 6;
static constexpr int32_t QS_DEV_ROUTE_FALLBACK = 7;

static __aicore__ inline void DispatchQuantScaleCalib(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int32_t routeId, int64_t mLen, int64_t cLen,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3)
{
#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)
    if (routeId == QS_DEV_ROUTE_TINY_1CH) {
        QsRunTiny1Ch(x, scale, zp, q, p0);
    } else if (routeId == QS_DEV_ROUTE_TINY_SYM) {
        QsRunTinySym(x, scale, zp, q, mLen, p0);
    } else if (routeId == QS_DEV_ROUTE_TINY_ASYM) {
        QsRunTinyAsym(x, scale, zp, q, p0);
    } else if (routeId == QS_DEV_ROUTE_PCT_TOP2) {
        QsRunPctTop2(x, scale, zp, q, p0, p1, p2, p3);
    } else if (routeId == QS_DEV_ROUTE_PCT_TOPK4) {
        QsRunPctTopK4(x, scale, zp, q, p0, p1, p2, p3);
    } else if (routeId == QS_DEV_ROUTE_WIDE_128) {
        QsRunWide128(x, scale, zp, q, mLen, cLen, p0);
    } else if (routeId == QS_DEV_ROUTE_LARGE_M) {
        QsRunLargeMSplit(x, scale, zp, q, mLen, p0);
    } else {
        QsRunFallback(x, scale, zp, q, mLen, cLen, p0, p1);
    }
#else
    (void)x;
    (void)scale;
    (void)zp;
    (void)q;
    (void)routeId;
    (void)mLen;
    (void)cLen;
    (void)p0;
    (void)p1;
    (void)p2;
    (void)p3;
#endif
}

}

#endif
