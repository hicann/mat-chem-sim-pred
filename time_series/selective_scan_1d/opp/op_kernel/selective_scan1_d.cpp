/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define SELECTIVE_SCAN_OPP
#include "selective_scan_1d_kernel.h"

extern "C" __global__ __aicore__ void selective_scan1_d(
    GM_ADDR u, GM_ADDR delta, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const SelectiveScanTiling shape{data.batch, data.length, data.dim, data.state};
    SelectiveScan1DKernel op;
    op.Init(u, delta, a, b, c, d, output, shape);
    op.Process();
}
