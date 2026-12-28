/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define NEIGHBOR_LIST_PBC_FIXED_K_OPP
#include "lib/matmul_intf.h"
#include "neighbor_list_pbc_fixed_k_kernel.h"

extern "C" __global__ __aicore__ void neighbor_list_pbc_fixed_k(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(data, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
    pbc_fixedk_dispatch::Run(pos, box, idx, dist, num, userWs, data);
}
