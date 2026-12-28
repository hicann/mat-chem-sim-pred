/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pbc_fixedk_core_eft.h"
#include "pbc_fixedk_micro_atom.h"
#include "pbc_fixedk_micro_common.h"
#include "pbc_fixedk_micro_engines.h"
#include "pbc_fixedk_direct_engine.h"
#include "pbc_fixedk_slaba_common.h"
#include "pbc_fixedk_slaba_cx_prep.h"
#include "pbc_fixedk_slaba_gen_prep.h"
#include "pbc_fixedk_slaba_general.h"
#include "pbc_fixedk_slaba_eft.h"
#include "pbc_fixedk_slaba_lean_prep.h"
#include "pbc_fixedk_slabb_engine.h"
#include "pbc_fixedk_grida_pass1.h"
#include "pbc_fixedk_grida_pass2b.h"
#include "pbc_fixedk_grida_emit.h"
#include "pbc_fixedk_grida_tail16.h"
#include "pbc_fixedk_grida_paths.h"
#include "pbc_fixedk_gridb_zshift.h"

namespace pbc_fixedk_dispatch {

#ifdef __DAV_C220_VEC__
template <typename Tiling>
__aicore__ __attribute__((always_inline)) inline void RunSmallKinds(
    __gm__ const float* gp, __gm__ const float* gb, __gm__ int32_t* gi, __gm__ float* gd, __gm__ int32_t* gn,
    const Tiling& data) {
  using namespace pbc_fusion_v62;
  if (data.kind == 1U) {
    if (get_subblockid() == 0) {
      AtomSolvers eng;
      eng.run_unit(gi, gd, gn, data.kLim);
    }
    return;
  }
  if (data.kind == 2U) {
    AtomSolvers eng;
    eng.run_batch(gi, gd, gn, data.bsz, data.kLim);
    return;
  }
  uint64_t bnk = pack_bnk(data.bsz, data.natoms, data.kLim);
  if (data.kind == 3U) {
    MicroUnitEngine eng;
    eng.run(gp, gb, gi, gd, gn, bnk, data.rCut);
  } else if (data.kind == 4U) {
    MicroSplitEngine eng;
    eng.run(gp, gb, gi, gd, gn, bnk, data.rCut);
  } else if (data.kind == 5U) {
    MicroBatchEngine eng;
    eng.run(gp, gb, gi, gd, gn, bnk, data.rCut);
  } else {
    MicroFlatEngine eng;
    eng.run(gp, gb, gi, gd, gn, data.bsz, data.natoms, data.kLim, data.rCut);
  }
}

template <typename Tiling>
__aicore__ __attribute__((always_inline)) inline void RunLargeKinds(
    __gm__ const float* gp, __gm__ const float* gb, __gm__ int32_t* gi, __gm__ float* gd, __gm__ int32_t* gn,
    __gm__ uint32_t* gws, const Tiling& data) {
  using namespace pbc_fusion_v62;
  uint64_t bnk = pack_bnk(data.bsz, data.natoms, data.kLim);
  if (data.kind == 7U) {
    DirectTileEngine eng;
    eng.run(gp, gb, gi, gd, gn, bnk, data.rCut);
  } else if (data.kind == 8U) {
    SlabBatchEngine eng;
    eng.run(gp, gb, gi, gd, gn, bnk, data.rCut);
  } else if (data.kind == 9U) {
    MediumScanEngine eng;
    eng.run(gp, gb, gi, gd, gn, data.bsz, data.natoms, data.kLim, data.rCut);
  } else {
    SpatialGridEngine eng;
    eng.run(gp, gb, gi, gd, gn, gws, data.bsz, data.natoms, data.kLim, data.rCut, data.nChunks);
  }
}
#endif

template <typename Tiling>
__aicore__ inline void Run(GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, GM_ADDR userWs,
                           const Tiling& data) {
#ifdef __DAV_C220_VEC__
  auto* gp = reinterpret_cast<__gm__ const float*>(pos);
  auto* gb = reinterpret_cast<__gm__ const float*>(box);
  auto* gi = reinterpret_cast<__gm__ int32_t*>(idx);
  auto* gd = reinterpret_cast<__gm__ float*>(dist);
  auto* gn = reinterpret_cast<__gm__ int32_t*>(num);
  auto* gws = reinterpret_cast<__gm__ uint32_t*>(userWs);
  if (data.kind <= 6U) {
    RunSmallKinds(gp, gb, gi, gd, gn, data);
  } else {
    RunLargeKinds(gp, gb, gi, gd, gn, gws, data);
  }
#else
  (void)pos;
  (void)box;
  (void)idx;
  (void)dist;
  (void)num;
  (void)userWs;
  (void)data;
#endif
}

}  // namespace pbc_fixedk_dispatch

#ifndef NEIGHBOR_LIST_PBC_FIXED_K_OPP
extern "C" __global__ __aicore__ void neighbor_list_pbc_fixed_k_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num, GM_ADDR userWs,
    NeighborListPbcFixedKTiling tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  pbc_fixedk_dispatch::Run(pos, box, idx, dist, num, userWs, tiling);
}
#endif
