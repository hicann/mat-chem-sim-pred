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


// ============================================================================
// LEAN __global__ KERNEL WRAPPERS (<= 64B register ABI, ZERO idle padding!)
// ============================================================================
extern "C" __global__ __aicore__ void revin_v9_l1_tiny(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                            uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunL1TinyRaw(x, y, mean, sdout, total);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_l1_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                             uint32_t B, uint32_t C, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunL1GenRaw<false>(x, nullptr, y, mean, sdout, B, C, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_l1_aff(GM_ADDR x, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                           GM_ADDR sdout, uint32_t B, uint32_t C, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunL1GenRaw<true>(x, beta, y, mean, sdout, B, C, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_l2_s1(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyL2Scalar1Raw(x, y, mean, sdout, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_l2_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                  uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyL2DmaRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_l2_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyL2DmaRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_l34_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                   uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyL34DmaRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_l34_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                 GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyL34DmaRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_dma_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                   uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyDmaPackRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_dma_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                 GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyDmaPackRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_c2l8_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                    uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyC2L8Raw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_c2l8_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                  GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyC2L8Raw<true>(x, gamma, beta, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_c2p2_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                    uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyC2Pow2LRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_tiny_c2p2_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                  GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunTinyC2Pow2LRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_l3c2_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                               uint32_t B, uint64_t partInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunL3C2VnchwRaw<false, false>(x, nullptr, nullptr, y, mean, sdout, B, partInfo, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_l3c2_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                             GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint64_t partInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunL3C2VnchwRaw<true, false>(x, gamma, beta, y, mean, sdout, B, partInfo, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_l3c2_nc(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                            GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint64_t partInfo,
                                            float eps, uint32_t aff) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
if (aff) revin_v9::RunL3C2VnchwRaw<true, true>(x, gamma, beta, y, mean, sdout, B, partInfo, eps);
    else     revin_v9::RunL3C2VnchwRaw<false, true>(x, nullptr, nullptr, y, mean, sdout, B, partInfo, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_small_l_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                  uint64_t blc, float eps, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunSmallLRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_small_l_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps,
                                                uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunSmallLRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_c1_l512_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                  uint64_t partInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunC1L512Raw<false, false>(x, nullptr, nullptr, y, mean, sdout, partInfo, eps, 0u);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_c1_l512_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                GM_ADDR mean, GM_ADDR sdout, uint64_t partInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunC1L512Raw<true, false>(x, gamma, beta, y, mean, sdout, partInfo, eps, 0u);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_c1_l512_nc(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                               GM_ADDR mean, GM_ADDR sdout, uint64_t partInfo, float eps,
                                               uint32_t aff, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
if (aff) revin_v9::RunC1L512Raw<true, true>(x, gamma, beta, y, mean, sdout, partInfo, eps, cacheMode);
    else     revin_v9::RunC1L512Raw<false, true>(x, nullptr, nullptr, y, mean, sdout, partInfo, eps, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_c1_aligned_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                     uint64_t blc, float eps, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunC1AlignedRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_c1_aligned_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                   GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps,
                                                   uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunC1AlignedRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_pow2c_1b_noaff(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                   uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunUbPow2C1BRaw<false>(x, nullptr, nullptr, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_pow2c_1b_aff(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                 GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunUbPow2C1BRaw<true>(x, gamma, beta, y, mean, sdout, blc, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_pow2c_multi(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint32_t L,
                                                uint32_t C, float eps, uint32_t affine, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunUbPow2CMultiRaw(x, gamma, beta, y, mean, sdout, B, L, C, eps, affine, cacheMode);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_lsplit_c64_noaff_vec(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                                         uint64_t blkInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunLSplitC64Raw<false, false>(x, nullptr, nullptr, y, mean, sdout, blkInfo, eps);
#endif
}
extern "C" __global__ __aicore__ void revin_v9_lsplit_c64_aff_vec(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                       GM_ADDR mean, GM_ADDR sdout, uint64_t blkInfo, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunLSplitC64Raw<true, false>(x, gamma, beta, y, mean, sdout, blkInfo, eps);
#endif
}


extern "C" __global__ __aicore__ void revin_v9_stream_2pass(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                 GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint32_t L,
                                                 uint32_t C, float eps, uint32_t affine, uint32_t cacheMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
revin_v9::RunStream2PassRaw(x, gamma, beta, y, mean, sdout, B, L, C, eps, affine, cacheMode);
#endif
}

// ============================================================================
// HOST DISPATCH WITH DYNAMIC L2 QUERY & SINGLE-WAVE CALIBRATION
// ============================================================================
