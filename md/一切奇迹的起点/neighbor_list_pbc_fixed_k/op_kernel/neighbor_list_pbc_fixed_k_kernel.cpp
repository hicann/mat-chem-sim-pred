/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kunit_nl_types.h"
#ifdef __DAV_C220_VEC__
#include "kunit_nl_single_atom.h"
#include "kunit_nl_micro_regimes.h"
#include "kunit_nl_batch_slab.h"
#include "kunit_nl_medium_tiled.h"
#include "kunit_nl_grid_driver.h"
#endif

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

__aicore__ inline void DispatchMicroAndSingle(const NlDispatchArgs& args, NlSolverRegime reg) {
    if (reg == NlSolverRegime::SingleAtomUnit) {
        run_single_atom_unit(args);
    } else if (reg == NlSolverRegime::SingleAtomBatch) {
        run_single_atom_batch(args);
    } else if (reg == NlSolverRegime::MicroSingleSmall) {
        run_micro_single_small(args);
    } else if (reg == NlSolverRegime::MicroSingleSplit) {
        run_micro_single_split(args);
    } else if (reg == NlSolverRegime::MicroBatched) {
        run_micro_batched(args);
    } else {
        run_micro_large_batch(args);
    }
}

__aicore__ inline void DispatchLargeRegimes(const NlDispatchArgs& args, NlSolverRegime reg) {
    if (reg == NlSolverRegime::DirectCompactTile) {
        run_direct_compact_tile(args);
    } else if (reg == NlSolverRegime::BatchSlabVector) {
        run_batch_slab_vector(args);
    } else if (reg == NlSolverRegime::MediumTiledScan) {
        run_medium_tiled_scan(args);
    } else {
        run_spatial_cell_grid(args);
    }
}

#endif

__aicore__ inline void ExecuteNlPbcDispatch(const NlDispatchArgs& args) {
#ifdef __DAV_C220_VEC__
    if (args.num_batches <= 0 || args.num_atoms <= 0 || args.top_k <= 0) {
        return;
    }
    NlSolverRegime reg = static_cast<NlSolverRegime>(args.regime);
    if (args.regime <= static_cast<uint32_t>(NlSolverRegime::MicroLargeBatch)) {
        DispatchMicroAndSingle(args, reg);
    } else {
        DispatchLargeRegimes(args, reg);
    }
#else
    (void)args;
#endif
}

}

#ifndef QIJI_NL_OPP_ENTRY
extern "C" __global__ __aicore__ void neighbor_list_pbc_fixed_k_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    GM_ADDR workspace, int64_t num_batches, int64_t num_atoms, int64_t top_k,
    float r_cut, int32_t grid_chunks, uint32_t regime) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    qiji_nl_pbc::NlDispatchArgs args;
    args.pos = reinterpret_cast<__gm__ const float*>(pos);
    args.box = reinterpret_cast<__gm__ const float*>(box);
    args.idx = reinterpret_cast<__gm__ int32_t*>(idx);
    args.dist = reinterpret_cast<__gm__ float*>(dist);
    args.num = reinterpret_cast<__gm__ int32_t*>(num);
    args.workspace = reinterpret_cast<__gm__ uint32_t*>(workspace);
    args.num_batches = num_batches;
    args.num_atoms = num_atoms;
    args.top_k = top_k;
    args.r_cut = r_cut;
    args.grid_chunks = grid_chunks;
    args.regime = regime;
    qiji_nl_pbc::ExecuteNlPbcDispatch(args);
}
#endif
