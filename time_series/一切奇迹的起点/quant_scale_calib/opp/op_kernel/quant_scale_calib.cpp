/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define QIJI_QS_OPP_KERNEL
#include "kernel_operator.h"
#include "quant_scale_calib_kernel.h"

extern "C" __global__ __aicore__ void quant_scale_calib(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    qiji_qs_dev::DispatchQuantScaleCalib(
        x, scale, zp, q, t.routeId, t.M, t.C, t.p0, t.p1, t.p2, t.p3);
}
