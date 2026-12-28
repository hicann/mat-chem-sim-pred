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

extern "C" __global__ __aicore__ void cg_noop_k(GM_ADDR out) { KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);  (void)out; }

extern "C" __global__ __aicore__ void cg_z_1x1_k(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    cg_v19::RunZ1x1(a, b, w, out);
#else
    cg_v19::Params p{1U, 1U, 1U, 1U, 1U, 1U};
    cg_v19::RunCpuExact(a, b, w, nullptr, out, p);
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_z_1d_row1_k(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunZ1dRow1(a, b, w, out, static_cast<uint32_t>(pk & 0xFFU), static_cast<uint32_t>((pk >> 8) & 0xFU));
#else
    (void)a; (void)b; (void)w; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_z_1d_vec_k(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunZ1dVec(a, b, w, out, static_cast<uint32_t>(pk & 0xFFU),
                      static_cast<uint32_t>((pk >> 8) & 0xFFU), static_cast<uint32_t>((pk >> 16) & 0xFU));
#else
    (void)a; (void)b; (void)w; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_z_w1_k(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunZW1(a, b, w, out, static_cast<uint32_t>(pk & 0xFFU), static_cast<uint32_t>((pk >> 8) & 0xFFU));
#else
    (void)a; (void)b; (void)w; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_z_row1_33_k(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunZRow133(a, b, w, path, out, static_cast<uint32_t>(pk & 0xFFU),
                       static_cast<uint32_t>((pk >> 8) & 0xFU), static_cast<uint32_t>((pk >> 16) & 0xFFU));
#else
    (void)a; (void)b; (void)w; (void)path; (void)out; (void)pk;
#endif
#endif
}


extern "C" __global__ __aicore__ void cg_k_row1_scalar(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    cg_v19::Params p = cg_v19::UnpackSmallParams(pk);
    set_mask_norm();
    cg_v19::RunRow1ScalarNpu(a, b, w, path, out, p);
#else
    (void)a; (void)b; (void)w; (void)path; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_k_p2_33(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0xFFFFULL), static_cast<uint32_t>((pk >> 16) & 0xFFULL),
        3U, 3U,
        static_cast<uint32_t>((pk >> 32) & 0xFULL), static_cast<uint32_t>((pk >> 36) & 0xFFULL)
    };
    set_mask_norm();
    cg_v19::RunP233DirectV4(a, b, w, path, out, p);
#else
    (void)a; (void)b; (void)w; (void)path; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_k_4wayc_v4(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0xFFFFULL), static_cast<uint32_t>((pk >> 16) & 0xFFULL),
        3U, 3U,
        static_cast<uint32_t>((pk >> 32) & 0xFULL), static_cast<uint32_t>((pk >> 36) & 0xFFULL)
    };
    uint32_t baseRows = static_cast<uint32_t>((pk >> 44) & 0xFFULL);
    uint32_t rem      = static_cast<uint32_t>((pk >> 52) & 0xFFULL);
    set_mask_norm();
    cg_v19::RunSmall4WayCleanV12(a, b, w, path, out, p, baseRows, rem);
#else
    (void)a; (void)b; (void)w; (void)path; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_k_compact64_v4(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    AscendC::ICachePreLoad(3);
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0xFFFFULL), static_cast<uint32_t>((pk >> 16) & 0xFFULL),
        3U, 3U,
        static_cast<uint32_t>((pk >> 24) & 0xFULL), static_cast<uint32_t>((pk >> 28) & 0xFULL)
    };
    uint32_t rowStep = static_cast<uint32_t>((pk >> 32) & 0xFFFFULL);
    set_mask_norm();
    cg_v19::RunSmallCompact64CleanV12(a, b, w, path, out, p, rowStep);
#else
    (void)a; (void)b; (void)w; (void)path; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_k_fold_33(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
#ifndef ASCENDC_CPU_DEBUG
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0xFFFFULL), static_cast<uint32_t>((pk >> 16) & 0xFFULL),
        3U, 3U,
        static_cast<uint32_t>((pk >> 32) & 0xFULL), static_cast<uint32_t>((pk >> 36) & 0xFFULL)
    };
    set_mask_norm();
    cg_v19::RunSmallFoldNpu(a, b, w, path, out, p);
#else
    (void)a; (void)b; (void)w; (void)path; (void)out; (void)pk;
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_k_small_soa(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0xFFFFULL), static_cast<uint32_t>((pk >> 16) & 0xFFULL),
        static_cast<uint32_t>((pk >> 24) & 0xFULL), static_cast<uint32_t>((pk >> 28) & 0xFULL),
        static_cast<uint32_t>((pk >> 32) & 0xFULL), static_cast<uint32_t>((pk >> 36) & 0xFFULL)
    };
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunSmallExactSoaNpu(a, b, w, path, out, p);
#else
    cg_v19::RunCpuExact(a, b, w, path, out, p);
#endif
#endif
}

extern "C" __global__ __aicore__ void cg_k_micro_exact(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, uint64_t pk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    cg_v19::Params p{
        static_cast<uint32_t>(pk & 0xFFFFULL), static_cast<uint32_t>((pk >> 16) & 0xFFULL),
        static_cast<uint32_t>((pk >> 24) & 0xFULL), static_cast<uint32_t>((pk >> 28) & 0xFULL),
        static_cast<uint32_t>((pk >> 32) & 0xFULL), static_cast<uint32_t>((pk >> 36) & 0xFFULL)
    };
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
    cg_v19::RunMicroExactNpu(a, b, w, path, out, p);
#else
    cg_v19::RunCpuExact(a, b, w, path, out, p);
#endif
#endif
}
