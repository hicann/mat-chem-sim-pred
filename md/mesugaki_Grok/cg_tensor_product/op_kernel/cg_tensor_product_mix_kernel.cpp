/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_impl.h"

extern "C" __global__ __aicore__ void cg_cube_mix_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path,
                                                 GM_ADDR out, GM_ADDR wsBase, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0x7FFFFFFULL),
        static_cast<uint32_t>((pk >> 27) & 0xFFULL),
        static_cast<uint32_t>((pk >> 35) & 0xFULL),
        static_cast<uint32_t>((pk >> 39) & 0xFULL),
        static_cast<uint32_t>((pk >> 43) & 0xFULL),
        static_cast<uint32_t>((pk >> 47) & 0xFFULL)
    };
#if defined(__DAV_C220_CUBE__)
    cg_v19::RunCubeMixAic(out, wsBase, p);
#else
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunCubeMixAiv(a, b, w, path, out, wsBase, p);
#else
    (void)wsBase;
    cg_v19::RunCpuExact(a, b, w, path, out, p);
#endif
#endif
}
