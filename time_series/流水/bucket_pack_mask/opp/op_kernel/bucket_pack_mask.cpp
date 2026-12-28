/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define BUCKET_PACK_MASK_OPP
#include "lib/matmul_intf.h"
#include "bucket_pack_mask_kernel.h"

extern "C" __global__ __aicore__ void bucket_pack_mask(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    bucket_pack_dispatch::Run(seqs, offsets, packed, mask, inverse, caps, data);
}
