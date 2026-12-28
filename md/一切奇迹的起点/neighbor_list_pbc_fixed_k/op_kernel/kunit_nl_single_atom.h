/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_SINGLE_ATOM_H
#define QIJI_NL_KUNIT_SINGLE_ATOM_H

#include "kunit_nl_sync_dma.h"
#include "kunit_nl_vec_alu.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

__aicore__ inline void fill_single_atom_ub(int32_t Ki) {
    PipeSync sync;
    __ubuf__ uint64_t* u64_i = ub_ptr<uint64_t>(SingleAtomUb::kIdxOff);
    __ubuf__ uint64_t* u64_d = ub_ptr<uint64_t>(SingleAtomUb::kDistOff);
    __ubuf__ int32_t* ub_num = ub_ptr<int32_t>(SingleAtomUb::kNumOff);
    int32_t pairs = (Ki + 1) >> 1;
    for (int32_t p = 0; p < pairs; ++p) {
        u64_i[p] = 0xFFFFFFFFFFFFFFFFULL;
        u64_d[p] = 0x7F8000007F800000ULL;
    }
    ub_num[0] = 0;
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
}

__aicore__ NL_SEC_ANCHOR inline void run_single_atom_unit(const NlDispatchArgs& args) {
    if (get_block_idx() != 0 || get_subblockid() != 0) {
        return;
    }
    DmaBridge dma;
    int32_t Ki = nl_i32(args.top_k);
    fill_single_atom_ub(Ki);
    uint32_t sbytes = nl_u32(Ki * 4);
    dma_write_b32_aligned(args.idx, ub_ptr<int32_t>(SingleAtomUb::kIdxOff), sbytes);
    dma_write_b32_aligned(args.dist, ub_ptr<float>(SingleAtomUb::kDistOff), sbytes);
    dma.store_b32(args.num, ub_ptr<int32_t>(SingleAtomUb::kNumOff), 0, 1, 4u, 0, 0, 0, 0);
}

__aicore__ NL_SEC_COLD inline void run_single_atom_batch(const NlDispatchArgs& args) {
    PipeSync sync;
    DmaBridge dma;
    int64_t bid = nl_i64(get_block_idx()) * 2 + nl_i64(get_subblockid());
    int64_t bnum = nl_i64(get_block_num()) * 2;
    if (bnum <= 0) {
        return;
    }
    int32_t Ki = nl_i32(args.top_k);
    fill_single_atom_ub(Ki);
    uint32_t sbytes = nl_u32(Ki * 4);
    for (int64_t b = bid; b < args.num_batches; b += bnum) {
        int64_t off = b * args.top_k;
        dma_write_b32_aligned(args.idx + off, ub_ptr<int32_t>(SingleAtomUb::kIdxOff), sbytes);
        dma_write_b32_aligned(args.dist + off, ub_ptr<float>(SingleAtomUb::kDistOff), sbytes);
        dma.store_b32(args.num + b, ub_ptr<int32_t>(SingleAtomUb::kNumOff), 0, 1, 4u, 0, 0, 0, 0);
    }
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

#else

__aicore__ inline void run_single_atom_unit(const NlDispatchArgs& args) {
    (void)args;
}

__aicore__ inline void run_single_atom_batch(const NlDispatchArgs& args) {
    (void)args;
}

#endif

}

#endif
