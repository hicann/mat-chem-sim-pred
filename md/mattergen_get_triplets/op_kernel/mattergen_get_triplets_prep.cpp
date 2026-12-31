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

extern "C" __global__ __aicore__ void mattergen_get_triplets_prep(GM_ADDR edgeIndex, GM_ADDR degree, GM_ADDR start,
                                                                  GM_ADDR target, GM_ADDR csr, GM_ADDR fill,
                                                                  GM_ADDR outputOffset, GM_ADDR numTriplets,
                                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    if (AscendC::GetBlockIdx() != 0U)
    {
        return;
    }
    const __gm__ MattergenGetTripletsPrepKernelTiling* td =
        reinterpret_cast<const __gm__ MattergenGetTripletsPrepKernelTiling*>(tiling);
    mattergen_graph_device::GetTripletsPrep(
        reinterpret_cast<const __gm__ int64_t*>(edgeIndex), reinterpret_cast<__gm__ int64_t*>(degree),
        reinterpret_cast<__gm__ int64_t*>(start), reinterpret_cast<__gm__ int64_t*>(target),
        reinterpret_cast<__gm__ int64_t*>(csr), reinterpret_cast<__gm__ int64_t*>(fill),
        reinterpret_cast<__gm__ int64_t*>(outputOffset), reinterpret_cast<__gm__ int64_t*>(numTriplets), td->numEdges,
        td->numAtoms);
}
