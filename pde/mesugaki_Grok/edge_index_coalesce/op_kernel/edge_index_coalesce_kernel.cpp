/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "eic_tiny_u1.h"
#include "eic_u1_large.h"
#include "eic_s512_uk.h"
#include "eic_s512_noa.h"
#include "eic_s512_dup.h"
#include "eic_s512_ub_run.h"
#include "eic_s512_wide.h"
#include "eic_s512_wide_dup2.h"
#include "eic_s512_wide_d256.h"
#include "eic_s2k_dup2.h"
#include "eic_s2k_mc.h"
#include "eic_s4k_mc.h"
#include "eic_large_main.h"

#ifdef __DAV_C220_CUBE__
#define EDGE_AIV_CALL(expr) do { } while (0)
#else
#define EDGE_AIV_CALL(expr) do { set_mask_norm(); expr; set_mask_norm(); } while (0)
#endif

extern "C" __global__ __aicore__ void edge_coalesce_tiny(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                         GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                         GM_ADDR inv, uint64_t kd) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunTinyLeafKernel(s, t, a, os, ot, oa, inv, kd));
}

extern "C" __global__ __aicore__ void edge_coalesce_tiny_cold(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                              GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                              GM_ADDR inv, uint64_t kd) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunTinyColdKernel(s, t, a, os, ot, oa, inv, kd));
}

extern "C" __global__ __aicore__ void edge_coalesce_n1(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                       GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                       GM_ADDR inv, uint64_t kd) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunU1LeafKernelImpl<true>(s, t, a, os, ot, oa, inv, kd));
}

extern "C" __global__ __aicore__ void edge_coalesce_u1(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                       GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                       GM_ADDR inv, uint64_t kd) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunU1LeafKernelImpl<false>(s, t, a, os, ot, oa, inv, kd));
}

extern "C" __global__ __aicore__ void edge_coalesce_u1_general(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                               GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                               GM_ADDR inv, uint64_t kd) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunU1GeneralKernel(s, t, a, os, ot, oa, inv, kd));
}

extern "C" __global__ __aicore__ void edge_coalesce_u1_large_nomalloc(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                      GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                      GM_ADDR inv, uint64_t kdFlags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunU1LargeNoMallocKernel(s, t, a, os, ot, oa, inv, kdFlags));
}

extern "C" __global__ __aicore__ void edge_coalesce_u1_large_mc(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                GM_ADDR inv, GM_ADDR ws, uint64_t kdFlags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunU1LargeMcKernel(s, t, a, os, ot, oa, inv, ws, kdFlags));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_uk_sh(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                   GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                   GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512UkKernel<true>(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_uk_k30(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                    GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                    GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512UkKernel<false>(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_noa(GM_ADDR s, GM_ADDR t,
                                                                 GM_ADDR os, GM_ADDR ot,
                                                                 GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512NoaKernel(s, t, os, ot, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_dup2(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                  GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                  GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512Dup2Kernel(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_fewdup(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                    GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                    GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512FewDupKernel(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_ub(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                GM_ADDR inv, SmallPlan p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512UbKernel(s, t, a, os, ot, oa, inv, p));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_wide(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                  GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                  GM_ADDR inv, SmallPlan p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512WideKernel(s, t, a, os, ot, oa, inv, p));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_wide_dup2(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                       GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                       GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512WideDup2Kernel(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small512_wide_d256(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                       GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                       GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall512WideD256Kernel(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small2k_dup2(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                                 GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                                 GM_ADDR inv, uint64_t meta) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall2kDup2Kernel(s, t, a, os, ot, oa, inv, meta));
}

extern "C" __global__ __aicore__ void edge_coalesce_small2k_mc(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                               GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                               GM_ADDR inv, SmallPlan p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmall2kMcKernel(s, t, a, os, ot, oa, inv, p));
}

extern "C" __global__ __aicore__ void edge_coalesce_small4k_mc(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                               GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                               GM_ADDR inv, SmallPlan p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunSmallMcKernel(s, t, a, os, ot, oa, inv, p));
}

extern "C" __global__ __aicore__ void edge_coalesce_large(GM_ADDR s, GM_ADDR t, GM_ADDR a,
                                                          GM_ADDR os, GM_ADDR ot, GM_ADDR oa,
                                                          GM_ADDR inv, GM_ADDR ws, LargePlan p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
  EDGE_AIV_CALL(edge_v5::RunLargeKernel(s, t, a, os, ot, oa, inv, ws, p));
}
