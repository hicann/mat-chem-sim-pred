/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "revin_norm_impl.h"

extern "C" __global__ __aicore__ void revin_v9_lsplit_c64_noaff_mix(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                            uint64_t blkInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    (void)x; (void)y; (void)mean; (void)sdout; (void)blkInfo; (void)eps;
    return;
#else
    revin_v9::RunLSplitC64Raw<false, true>(x, nullptr, nullptr, y, mean, sdout, blkInfo, eps);
#endif
}

extern "C" __global__ __aicore__ void revin_v9_lsplit_c64_aff_mix(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                          GM_ADDR mean, GM_ADDR sdout, uint64_t blkInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    (void)x; (void)gamma; (void)beta; (void)y; (void)mean; (void)sdout; (void)blkInfo; (void)eps;
    return;
#else
    revin_v9::RunLSplitC64Raw<true, true>(x, gamma, beta, y, mean, sdout, blkInfo, eps);
#endif
}
