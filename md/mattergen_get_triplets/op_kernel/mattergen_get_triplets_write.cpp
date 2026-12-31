/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../common/mattergen_graph_kernel_impl.h"
#include "mattergen_get_triplets_tiling.h"

extern "C" __global__ __aicore__ void mattergen_get_triplets_write(GM_ADDR target, GM_ADDR start, GM_ADDR csr,
                                                                   GM_ADDR outputOffset, GM_ADDR numTriplets,
                                                                   GM_ADDR id3Ba, GM_ADDR id3Ca, GM_ADDR id3Ragged,
                                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    if (AscendC::GetBlockIdx() != 0U)
    {
        return;
    }
    const __gm__ MattergenGetTripletsWriteKernelTiling* td =
        reinterpret_cast<const __gm__ MattergenGetTripletsWriteKernelTiling*>(tiling);
    mattergen_graph_device::GetTripletsWrite(
        reinterpret_cast<const __gm__ int64_t*>(target), reinterpret_cast<const __gm__ int64_t*>(start),
        reinterpret_cast<const __gm__ int64_t*>(csr), reinterpret_cast<const __gm__ int64_t*>(outputOffset),
        reinterpret_cast<const __gm__ int64_t*>(numTriplets), reinterpret_cast<__gm__ int64_t*>(id3Ba),
        reinterpret_cast<__gm__ int64_t*>(id3Ca), reinterpret_cast<__gm__ int64_t*>(id3Ragged), td->numEdges,
        td->tripletCapacity);
}
