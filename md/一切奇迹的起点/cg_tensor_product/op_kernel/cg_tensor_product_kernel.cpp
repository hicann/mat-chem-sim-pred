/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_CG_TENSOR_PRODUCT_KERNEL_H
#define QIJI_CG_TENSOR_PRODUCT_KERNEL_H

#include "kunit_cg_common.h"
#include "kunit_cg_general.h"
#include "kunit_cg_small_vec.h"
#include "kunit_cg_r8_vec64.h"
#include "kunit_cg_c13.h"
#include "kunit_cg_c14_cube_rescue.h"
#include "kunit_cg_c14_fast_rescue.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void DispatchCgVecOnly(const CgKernelArgs& args, int32_t routeMode) {
    if (routeMode == kRouteS1) {
        RunCgS1(args);
    } else if (routeMode == kRouteBn1) {
        RunCgBn1(args);
    } else if (routeMode == kRouteW1) {
        RunCgW1(args);
    } else if (routeMode == kRouteR8) {
        RunCgR8(args);
    } else if (routeMode == kRouteVec64) {
        RunCgVec64(args);
    } else if (routeMode == kRouteC13) {
        RunCgC13(args);
    } else {
        RunCgGeneral(args);
    }
}

#endif

__aicore__ inline void InvokeCgProdDevice(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt,
    int32_t loRows, int32_t width, int32_t routeMode) {
    if (bn <= 0 || pCnt <= 0 || width <= 0) {
        return;
    }
    CgKernelArgs args;
    args.a = reinterpret_cast<__gm__ const float*>(a);
    args.b = reinterpret_cast<__gm__ const float*>(b);
    args.w = reinterpret_cast<__gm__ const float*>(w);
    args.path = reinterpret_cast<__gm__ const int32_t*>(path);
    args.out = reinterpret_cast<__gm__ float*>(out);
    args.bn = bn;
    args.w1 = w1;
    args.w2 = w2;
    args.pCnt = pCnt;
    args.loRows = loRows;
    args.width = width;
    if (routeMode == kRouteC14Cube) {
        RunCgC14Cube(args);
        return;
    }
    if (routeMode == kRouteC14Fast) {
        RunCgC14Fast(args);
        return;
    }
#ifdef __DAV_C220_VEC__
    DispatchCgVecOnly(args, routeMode);
#endif
}

}

#ifndef QIJI_CG_OPP_ENTRY
extern "C" __global__ __aicore__ void cg_tensor_product_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt,
    int32_t loRows, int32_t width, int32_t routeMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    qiji_cg_prod::InvokeCgProdDevice(
        a, b, w, path, out, bn, w1, w2, pCnt, loRows, width, routeMode);
}
#endif

#endif
