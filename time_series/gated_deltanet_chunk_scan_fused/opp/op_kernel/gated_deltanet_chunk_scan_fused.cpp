/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("gated_deltanet_chunk_scan_kernel_impl.h")
#include "gated_deltanet_chunk_scan_kernel_impl.h"
#else
#include "../../op_kernel/gated_deltanet_chunk_scan_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void gated_deltanet_chunk_scan_fused(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR alpha, GM_ADDR beta, GM_ADDR initState,
    GM_ADDR out, GM_ADDR finalState,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const GatedDeltanetChunkScanTiling params{data.batch_size, data.num_heads, data.seq_len, data.head_dim,
        data.tile_len};
    GatedDeltanetChunkScanKernel kernel;
    kernel.Init(q, k, v, alpha, beta, initState, out, finalState, params);
    kernel.Process();
}
