/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_GRID_DRIVER_H
#define QIJI_NL_KUNIT_GRID_DRIVER_H

#include "kunit_nl_grid_pass1.h"
#include "kunit_nl_grid_pass2.h"
#include "kunit_nl_grid_pass3.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

__aicore__ NL_SEC_GRID inline void run_spatial_cell_grid(const NlDispatchArgs& args) {
    PipeSync sync;
    NlGridWorkspace gw;
    if (!grid_init_workspace(args, gw)) {
        return;
    }
    NlGridDims gd;
    for (int64_t b = 0; b < args.num_batches; ++b) {
        grid_load_and_build_dims(args.box + b * 9, args.r_cut, gw.num_workers, gd);
        grid_pass1_bucket_atoms(args.pos + b * args.num_atoms * 3, gw, gd);
        sync.all_cores();
        grid_reduce_batch_flags(gw, args.r_cut, gd);
        grid_pass2_scatter_csr(gw, gd);
        sync.all_cores();
        grid_pass3_eval_cells(args, b, gw, gd);
        if (b + 1 < args.num_batches) {
            sync.all_cores();
        }
    }
}

#else

__aicore__ inline void run_spatial_cell_grid(const NlDispatchArgs& args) {
    (void)args;
}

#endif

}

#endif
