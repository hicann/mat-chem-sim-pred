/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_MICRO_REGIMES_H
#define QIJI_NL_KUNIT_MICRO_REGIMES_H

#include "kunit_nl_micro_common.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

__aicore__ NL_SEC_HOT inline void run_micro_single_small(const NlDispatchArgs& args) {
    if (get_block_idx() != 0 || get_subblockid() != 0) {
        return;
    }
    MicroBatchState st;
    int32_t Ni = nl_i32(args.num_atoms);
    micro_load_batch_geometry(args.pos, args.box, Ni, args.r_cut, st);
    micro_eval_row_range(args, 0, 0, Ni, st);
}

__aicore__ NL_SEC_HOT inline void run_micro_single_split(const NlDispatchArgs& args) {
    int32_t wid = nl_i32(get_block_idx()) * 2 + nl_i32(get_subblockid());
    int32_t wnum = nl_i32(get_block_num()) * 2;
    if (wnum <= 0) {
        return;
    }
    int32_t Ni = nl_i32(args.num_atoms);
    int32_t per = (Ni + wnum - 1) / wnum;
    int32_t r0 = wid * per;
    if (r0 >= Ni) {
        return;
    }
    int32_t r1 = r0 + per;
    if (r1 > Ni) {
        r1 = Ni;
    }
    MicroBatchState st;
    micro_load_batch_geometry(args.pos, args.box, Ni, args.r_cut, st);
    micro_eval_row_range(args, 0, r0, r1, st);
}

__aicore__ NL_SEC_HOT inline void run_micro_batched(const NlDispatchArgs& args) {
    int64_t bid = nl_i64(get_block_idx()) * 2 + nl_i64(get_subblockid());
    if (bid >= args.num_batches) {
        return;
    }
    MicroBatchState st;
    int32_t Ni = nl_i32(args.num_atoms);
    micro_load_batch_geometry(args.pos + bid * args.num_atoms * 3, args.box + bid * 9, Ni, args.r_cut, st);
    micro_eval_row_range(args, bid, 0, Ni, st);
}

__aicore__ NL_SEC_COLD inline void run_micro_large_batch(const NlDispatchArgs& args) {
    int64_t bid = nl_i64(get_block_idx()) * 2 + nl_i64(get_subblockid());
    int64_t bnum = nl_i64(get_block_num()) * 2;
    if (bnum <= 0) {
        return;
    }
    int32_t Ni = nl_i32(args.num_atoms);
    MicroBatchState st;
    for (int64_t b = bid; b < args.num_batches; b += bnum) {
        micro_load_batch_geometry(args.pos + b * args.num_atoms * 3, args.box + b * 9, Ni, args.r_cut, st);
        micro_eval_row_range(args, b, 0, Ni, st);
    }
}

#else

__aicore__ inline void run_micro_single_small(const NlDispatchArgs& args) {
    (void)args;
}

__aicore__ inline void run_micro_single_split(const NlDispatchArgs& args) {
    (void)args;
}

__aicore__ inline void run_micro_batched(const NlDispatchArgs& args) {
    (void)args;
}

__aicore__ inline void run_micro_large_batch(const NlDispatchArgs& args) {
    (void)args;
}

#endif

}

#endif
