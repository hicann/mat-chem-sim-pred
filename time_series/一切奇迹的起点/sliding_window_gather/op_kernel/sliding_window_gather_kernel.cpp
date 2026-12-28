/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kunit_sw_common.h"
#include "kunit_sw_mix_cpy_sp8.h"
#include "kunit_sw_mix_gather.h"
#include "kunit_sw_contig.h"
#include "kunit_sw_med64.h"
#include "kunit_sw_hov32k.h"
#include "kunit_sw_ov4x.h"
#include "kunit_sw_fallback.h"
#ifndef QIJI_SW_OPP_KERNEL
#include "../op_host/sliding_window_gather_tiling.h"
#endif

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

__aicore__ inline bool SwDispatchSmallRoutes(
    int32_t routeId, __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    uint64_t sc, uint64_t ic)
{
    if (routeId == SW_DEV_ROUTE_MIX_CPY) {
        SwRunMixCpy(gx, gy, gi, sc);
        return true;
    }
    if (routeId == SW_DEV_ROUTE_MIX_G2D_W4) {
        SwRunMixG2dW4(gx, gy, gi, sc);
        return true;
    }
    if (routeId == SW_DEV_ROUTE_MIX_G1D) {
        SwRunMixG1d(gx, gy, gi, sc, ic);
        return true;
    }
    if (routeId == SW_DEV_ROUTE_MIX_SP8) {
        SwRunMixSp8(gx, gy, gi, sc);
        return true;
    }
    return false;
}

__aicore__ inline bool SwDispatchFastRoutes(
    int32_t routeId, __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    int64_t numWin, int64_t segE, int64_t activeAiv,
    uint64_t qr, uint64_t sc, uint64_t ic, uint64_t rcp)
{
    if (routeId == SW_DEV_ROUTE_CONTIG_2STG) {
        SwRunContig2Stg(gx, gy, gi, activeAiv, qr);
        return true;
    }
    if (routeId == SW_DEV_ROUTE_HOV32K_3S) {
        SwRunHov32k3s(gx, gy, gi, activeAiv, numWin, sc, ic, rcp);
        return true;
    }
    if (routeId == SW_DEV_ROUTE_MED64_4C) {
        SwRunMed64FourCore(gx, gy, gi, activeAiv, numWin, segE);
        return true;
    }
    if (routeId == SW_DEV_ROUTE_OV4X_DBUF8) {
        SwRunOv4xDbuf8(gx, gy, gi, activeAiv, numWin);
        return true;
    }
    return false;
}

#endif

__aicore__ inline void DispatchSlidingWindowGather(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    int32_t routeId, int64_t numWin, int64_t dimC, int64_t winSize,
    int64_t stride, int64_t dilation, int64_t segE, int64_t activeAiv,
    uint64_t qr, uint64_t sc, uint64_t ic, uint64_t rcp)
{
#ifdef __DAV_C220_VEC__
    if (routeId == SW_DEV_ROUTE_NOOP || numWin <= 0) {
        return;
    }
    __gm__ float* gx = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* gy = reinterpret_cast<__gm__ float*>(out);
    __gm__ int32_t* gi = reinterpret_cast<__gm__ int32_t*>(index);
    if (SwDispatchSmallRoutes(routeId, gx, gy, gi, sc, ic)) {
        return;
    }
    if (SwDispatchFastRoutes(routeId, gx, gy, gi, numWin, segE, activeAiv, qr, sc, ic, rcp)) {
        return;
    }
    if (routeId == SW_DEV_ROUTE_FB_F16) {
        SwRunFallbackF16(
            activeAiv, reinterpret_cast<__gm__ uint16_t*>(x),
            reinterpret_cast<__gm__ uint16_t*>(out), gi,
            numWin, dimC, winSize, stride, dilation);
    } else {
        SwRunFallbackF32(activeAiv, gx, gy, gi, numWin, dimC, winSize, stride, dilation);
    }
#else
    (void)x;
    (void)out;
    (void)index;
    (void)routeId;
    (void)numWin;
    (void)dimC;
    (void)winSize;
    (void)stride;
    (void)dilation;
    (void)segE;
    (void)activeAiv;
    (void)qr;
    (void)sc;
    (void)ic;
    (void)rcp;
#endif
}

}

#ifndef QIJI_SW_OPP_KERNEL
extern "C" __global__ __aicore__ void sliding_window_gather_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, GM_ADDR tilingBuf)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_C220_VEC__
    __gm__ const qiji_sw_host::SwDispatchTiling* t =
        reinterpret_cast<__gm__ const qiji_sw_host::SwDispatchTiling*>(tilingBuf);
    qiji_sw_dev::DispatchSlidingWindowGather(
        x, out, index,
        t->routeId, t->numWin, t->dimC, t->winSize, t->stride, t->dilation,
        t->segE, t->activeAiv, t->qr, t->sc, t->ic, t->rcp);
#else
    (void)x;
    (void)out;
    (void)index;
    (void)tilingBuf;
#endif
}
#endif
