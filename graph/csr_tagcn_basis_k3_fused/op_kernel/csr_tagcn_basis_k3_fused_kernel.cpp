/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../spectral_basis_kernel_common.h"

#ifndef GRAPH_OPP
extern "C" __global__ __aicore__ void csr_tagcn_basis_k3_fused_stage1_kernel(GM_ADDR rowPtr, GM_ADDR sourceIndex,
                                                                             GM_ADDR norm, GM_ADDR features,
                                                                             GM_ADDR basis, GM_ADDR workspace,
                                                                             GM_ADDR tiling)
{
    (void)workspace;
    SpectralBasis::Run(rowPtr, sourceIndex, norm, features, basis, tiling, 4U, 0U);
}

extern "C" __global__ __aicore__ void csr_tagcn_basis_k3_fused_stage2_kernel(GM_ADDR rowPtr, GM_ADDR sourceIndex,
                                                                             GM_ADDR norm, GM_ADDR features,
                                                                             GM_ADDR basis, GM_ADDR workspace,
                                                                             GM_ADDR tiling)
{
    (void)workspace;
    SpectralBasis::Run(rowPtr, sourceIndex, norm, features, basis, tiling, 4U, 2U);
}

extern "C" __global__ __aicore__ void csr_tagcn_basis_k3_fused_stage3_kernel(GM_ADDR rowPtr, GM_ADDR sourceIndex,
                                                                             GM_ADDR norm, GM_ADDR features,
                                                                             GM_ADDR basis, GM_ADDR workspace,
                                                                             GM_ADDR tiling)
{
    (void)workspace;
    SpectralBasis::Run(rowPtr, sourceIndex, norm, features, basis, tiling, 4U, 3U);
}
#endif
