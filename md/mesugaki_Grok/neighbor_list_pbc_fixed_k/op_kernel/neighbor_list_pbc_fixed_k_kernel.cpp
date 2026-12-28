/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"

#pragma clang fp contract(off)

#ifdef __DAV_C220_VEC__
#include "nlp_common_ub.h"
#include "nlp_real_core.h"
#include "nlp_real_box.h"
#include "nlp_vec_eft.h"
#include "nlp_sort_pack.h"
#include "nlp_fast_box.h"
#include "nlp_exact_fast.h"
#include "nlp_prewrap48.h"
#include "nlp_refine48_common.h"
#include "nlp_refine48_wrapped.h"
#include "nlp_refine48_bit.h"
#include "nlp_single_atom.h"
#include "nlp_tiny_fixup.h"
#include "nlp_tiny_tric.h"
#include "nlp_tiny_kernel.h"
#include "nlp_med_ub_pack.h"
#include "nlp_med_tric48.h"
#include "nlp_med128_ub.h"
#include "nlp_refine_pairs48_shift.h"
#include "nlp_refine_pairs48_ultra_prep.h"
#include "nlp_refine_pairs48_ultra.h"
#include "nlp_tie_break.h"
#include "nlp_med128_io.h"
#include "nlp_med128_dense_tie.h"
#include "nlp_med128_tric_direct.h"
#include "nlp_med128_guarded.h"
#include "nlp_med128_helpers.h"
#include "nlp_med128_strip.h"
#include "nlp_med128_kernel.h"
#include "nlp_med_fast_fixup.h"
#include "nlp_med_fast_range.h"
#include "nlp_med_allpairs_kernel.h"
#include "nlp_t2_grid.h"
#include "nlp_t2_s1_fallback.h"
#include "nlp_t2_s1a.h"
#include "nlp_t2_s1b.h"
#include "nlp_t2_s2_ub.h"
#include "nlp_t2_s2_fixup_slow.h"
#include "nlp_t2_s2_gen_chunk.h"
#include "nlp_t2_s2_fallback.h"
#include "nlp_t2_s2_pencil.h"
#include "nlp_t2_s2_cold.h"
#include "nlp_t2_s2_inline.h"
#include "nlp_t2_s2_loop_helpers.h"
#include "nlp_t2_s2_loop.h"
#include "nlp_t2_kernel.h"
#else
template <typename... Args>
__aicore__ inline void NlpIgnoreUnused(const Args&...) {}
#endif  // __DAV_C220_VEC__

extern "C" __global__ __aicore__ void neighbor_single_atom_kernel(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm, int32_t B, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    neighbor_v5::neighbor_single_atom_kernel_impl(idxGm, distGm, numGm, B, K);
#else
    NlpIgnoreUnused(idxGm, distGm, numGm, B, K);
#endif
}

extern "C" __global__ __aicore__ void neighbor_tiny_allpairs_kernel(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t N, int32_t K, float rc)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    neighbor_v5::neighbor_tiny_allpairs_kernel_impl(posGm, boxGm, idxGm, distGm, numGm, B, N, K, rc);
#else
    NlpIgnoreUnused(posGm, boxGm, idxGm, distGm, numGm, B, N, K, rc);
#endif
}

extern "C" __global__ __aicore__ void neighbor_med128_kernel(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t N, int32_t K, float rc, int32_t atomUnit, int32_t coresPerBatch)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    neighbor_v5::neighbor_med128_kernel_impl(
        posGm, boxGm, idxGm, distGm, numGm, B, N, K, rc, atomUnit, coresPerBatch);
#else
    NlpIgnoreUnused(posGm, boxGm, idxGm, distGm, numGm, B, N, K, rc, atomUnit, coresPerBatch);
#endif
}

extern "C" __global__ __aicore__ void neighbor_med_allpairs_kernel(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t N, int32_t K, float rc, int32_t atomUnit, int32_t coresPerBatch)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    neighbor_v5::neighbor_med_allpairs_kernel_impl(
        posGm, boxGm, idxGm, distGm, numGm, B, N, K, rc, atomUnit, coresPerBatch);
#else
    NlpIgnoreUnused(posGm, boxGm, idxGm, distGm, numGm, B, N, K, rc, atomUnit, coresPerBatch);
#endif
}

extern "C" __global__ __aicore__ void neighbor_cell_list_kernel(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    GM_ADDR extWsGm, int32_t B, int32_t N, int32_t K, float rc)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    neighbor_v5::neighbor_cell_list_kernel_impl(posGm, boxGm, idxGm, distGm, numGm, extWsGm, B, N, K, rc);
#else
    NlpIgnoreUnused(posGm, boxGm, idxGm, distGm, numGm, extWsGm, B, N, K, rc);
#endif
}
