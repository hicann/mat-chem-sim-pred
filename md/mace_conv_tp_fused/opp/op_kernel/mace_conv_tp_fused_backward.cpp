/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define MACE_OPP
#include "mace_conv_tp_fused_kernel.h"

extern "C" __global__ __aicore__ void mace_conv_tp_fused_backward(
    GM_ADDR grad_out, GM_ADDR x, GM_ADDR yt, GM_ADDR w, GM_ADDR plan, GM_ADDR idx,
    GM_ADDR grad_x, GM_ADDR grad_w, GM_ADDR grad_yt, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    AscendC::TPipe pipe;
    KernelMaceConvTpBwd op(&pipe);
    op.Init(grad_out, x, yt, w, grad_x, grad_w, grad_yt, plan, idx, (__gm__ MaceConvTpTiling*)tiling);
    op.Process();
}
