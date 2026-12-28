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

// Resource-only public entry; ordered Prep/Write execution is provided by ACLNN.
extern "C" __global__ __aicore__ void mattergen_sorted_csr_triplet_enumerate(GM_ADDR sortedValue, GM_ADDR rowptr,
                                                                             GM_ADDR query, GM_ADDR id3Ba,
                                                                             GM_ADDR id3Ca, GM_ADDR id3Ragged,
                                                                             GM_ADDR numTriplets, GM_ADDR workspace,
                                                                             GM_ADDR tiling)
{
    (void)sortedValue;
    (void)rowptr;
    (void)query;
    (void)id3Ba;
    (void)id3Ca;
    (void)id3Ragged;
    (void)numTriplets;
    (void)workspace;
    (void)tiling;
}
