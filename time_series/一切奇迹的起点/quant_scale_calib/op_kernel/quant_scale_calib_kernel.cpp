/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_scalar_math.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"
#include "kunit_qs_tiny1ch.h"
#include "kunit_qs_tinysym.h"
#include "kunit_qs_tinyasym.h"
#include "kunit_qs_pct_top2.h"
#include "kunit_qs_pct_topk4.h"
#include "kunit_qs_wide128.h"
#include "kunit_qs_largem_p1.h"
#include "kunit_qs_largem_p2.h"
#include "kunit_qs_fallback.h"
#include "kunit_qs_dispatch.h"

#ifndef QIJI_QS_OPP_KERNEL

extern "C" __global__ __aicore__ void quant_scale_calib_kernel(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, GM_ADDR workspace)
{
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)
    __ubuf__ uint64_t* tU = reinterpret_cast<__ubuf__ uint64_t*>(0);
    __gm__ uint64_t* tG = reinterpret_cast<__gm__ uint64_t*>(workspace);
    copy_gm_to_ubuf(tU, tG, 0, 1, 2, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int64_t mLen = static_cast<int64_t>(tU[0]);
    int64_t cLen = static_cast<int64_t>(tU[1]);
    uint64_t p0 = tU[2];
    uint64_t p1 = tU[3];
    uint64_t p2 = tU[4];
    uint64_t p3 = tU[5];
    int32_t routeId = static_cast<int32_t>(static_cast<uint32_t>(tU[6] & 0xFFFFFFFFULL));
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    qiji_qs_dev::DispatchQuantScaleCalib(x, scale, zp, q, routeId, mLen, cLen, p0, p1, p2, p3);
#else
    (void)x;
    (void)scale;
    (void)zp;
    (void)q;
    (void)workspace;
#endif
}

#endif
