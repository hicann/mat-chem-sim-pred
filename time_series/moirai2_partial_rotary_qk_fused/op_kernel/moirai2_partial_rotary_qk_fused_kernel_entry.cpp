/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "moirai2_partial_rotary_qk_fused_kernel_impl.h"

extern "C" __global__ __aicore__ void moirai2_partial_rotary_qk_fused_kernel(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR cosine,
    GM_ADDR sine,
    GM_ADDR sequenceId,
    GM_ADDR queryOutput,
    GM_ADDR keyOutput,
    Moirai2PartialRotaryQkFusedTiling tiling)
{
    Moirai2PartialRotaryQkFusedKernel kernel;
    kernel.Init(query, key, cosine, sine, sequenceId, queryOutput, keyOutput, tiling);
    kernel.Process();
}
