/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_VEC_EFT_H
#define QIJI_NL_KUNIT_VEC_EFT_H

#include "kunit_nl_vec_alu.h"
#include "kunit_nl_sync_dma.h"
#include "kunit_nl_math_ds.h"

namespace qiji_nl_pbc {

__aicore__ inline void vec_two_sum(
    __ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* b,
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    alu.add(s, a, b, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t0, s, a, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t1, s, t0, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t2, a, t1, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t1, b, t0, rep);
    sync.barrier<PIPE_V>();
    alu.add(e, t2, t1, rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void vec_two_sum_scalar(
    __ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, float b,
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    alu.bias(s, a, b, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t0, s, a, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t1, s, t0, rep);
    alu.scale(t2, t0, -1.0f, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t0, a, t1, rep);
    alu.bias(t2, t2, b, rep);
    sync.barrier<PIPE_V>();
    alu.add(e, t0, t2, rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void vec_two_sqr(
    __ubuf__ float* p, __ubuf__ float* e, __ubuf__ float* a,
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2,
    __ubuf__ float* t3, __ubuf__ float* t4, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    alu.mul(p, a, a, rep);
    alu.scale(t0, a, 4097.0f, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t1, t0, a, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t2, t0, t1, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t3, a, t2, rep);
    sync.barrier<PIPE_V>();
    alu.mul(t0, t2, t2, rep);
    alu.mul(t1, t2, t3, rep);
    alu.mul(t4, t3, t3, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t0, t0, p, rep);
    alu.scale(t1, t1, 2.0f, rep);
    sync.barrier<PIPE_V>();
    alu.add(t0, t0, t1, rep);
    sync.barrier<PIPE_V>();
    alu.add(e, t0, t4, rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void vec_two_prod_split(
    __ubuf__ float* p, __ubuf__ float* e, __ubuf__ float* a,
    __ubuf__ float* a_hi, __ubuf__ float* a_lo, float b,
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t4,
    __ubuf__ float* t5, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    float bh = 0.0f;
    float bl = 0.0f;
    PeriodicMath::dekker_split(b, bh, bl);
    alu.scale(p, a, b, rep);
    alu.scale(t4, a_hi, bh, rep);
    alu.scale(t5, a_hi, bl, rep);
    alu.scale(t0, a_lo, bh, rep);
    alu.scale(t1, a_lo, bl, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t4, t4, p, rep);
    alu.add(t0, t0, t5, rep);
    sync.barrier<PIPE_V>();
    alu.add(t4, t4, t0, rep);
    sync.barrier<PIPE_V>();
    alu.add(e, t4, t1, rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void sterbenz_round_i32_to_f32(
    __ubuf__ float* ws, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    int32_t S = nl_i32(rep) * 64;
    __ubuf__ float* sx = ws + 2 * S;
    __ubuf__ float* sy = ws + 3 * S;
    __ubuf__ float* sz = ws + 4 * S;
    __ubuf__ float* t0 = ws + 8 * S;
    __ubuf__ float* t1 = ws + 9 * S;
    __ubuf__ float* t2 = ws + 10 * S;
    __ubuf__ int32_t* six = ub_ptr<int32_t>(ws + 14 * S);
    __ubuf__ int32_t* siy = ub_ptr<int32_t>(ws + 11 * S);
    __ubuf__ int32_t* siz = ub_ptr<int32_t>(ws + 12 * S);
    alu.rint_s(six, t0, rep);
    alu.rint_s(siy, t1, rep);
    alu.rint_s(siz, t2, rep);
    sync.barrier<PIPE_V>();
    alu.i32_to_f32(sx, six, rep);
    alu.i32_to_f32(sy, siy, rep);
    alu.i32_to_f32(sz, siz, rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void sterbenz_shift_diag(
    __ubuf__ float* ws, const float* L, const float* inv, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    int32_t S = nl_i32(rep) * 64;
    alu.scale(ws + 8 * S, ws + 5 * S, inv[0], rep);
    alu.scale(ws + 9 * S, ws + 6 * S, inv[4], rep);
    alu.scale(ws + 10 * S, ws + 7 * S, inv[8], rep);
    sync.barrier<PIPE_V>();
    sterbenz_round_i32_to_f32(ws, rep);
    alu.scale(ws + 8 * S, ws + 2 * S, L[0], rep);
    alu.scale(ws + 9 * S, ws + 3 * S, L[4], rep);
    alu.scale(ws + 10 * S, ws + 4 * S, L[8], rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void sterbenz_matvec3(
    __ubuf__ float* o0, __ubuf__ float* o1, __ubuf__ float* o2,
    __ubuf__ float* x0, __ubuf__ float* x1, __ubuf__ float* x2,
    const float* m, uint8_t rep) {
    VectorAlu alu;
    PipeSync sync;
    alu.scale(o0, x0, m[0], rep);
    alu.scale(o1, x0, m[1], rep);
    alu.scale(o2, x0, m[2], rep);
    sync.barrier<PIPE_V>();
    alu.axpy(o0, x1, m[3], rep);
    alu.axpy(o1, x1, m[4], rep);
    alu.axpy(o2, x1, m[5], rep);
    sync.barrier<PIPE_V>();
    alu.axpy(o0, x2, m[6], rep);
    alu.axpy(o1, x2, m[7], rep);
    alu.axpy(o2, x2, m[8], rep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void sterbenz_shift_gen(
    __ubuf__ float* ws, const float* L, const float* inv, uint8_t rep) {
    int32_t S = nl_i32(rep) * 64;
    sterbenz_matvec3(ws + 8 * S, ws + 9 * S, ws + 10 * S,
        ws + 5 * S, ws + 6 * S, ws + 7 * S, inv, rep);
    sterbenz_round_i32_to_f32(ws, rep);
    sterbenz_matvec3(ws + 8 * S, ws + 9 * S, ws + 10 * S,
        ws + 2 * S, ws + 3 * S, ws + 4 * S, L, rep);
}

__aicore__ inline bool sterbenz_finish_d2_mask(
    __ubuf__ float* ws, __ubuf__ uint64_t* mask_out,
    float pix, float piy, float piz,
    __ubuf__ float* pjx, __ubuf__ float* pjy, __ubuf__ float* pjz,
    float rc_hi, uint8_t rep, bool do_sqrt) {
    VectorAlu alu;
    PipeSync sync;
    int32_t S = nl_i32(rep) * 64;
    __ubuf__ float* t0 = ws + 8 * S;
    __ubuf__ float* t1 = ws + 9 * S;
    __ubuf__ float* t2 = ws + 10 * S;
    __ubuf__ float* t3 = ws + 11 * S;
    __ubuf__ float* t4 = ws + 12 * S;
    __ubuf__ float* t5 = ws + 13 * S;
    alu.add(t3, pjx, t3, rep);
    alu.add(t4, pjy, t4, rep);
    alu.add(t5, pjz, t5, rep);
    sync.barrier<PIPE_V>();
    alu.bias(t0, t0, pix, rep);
    alu.bias(t1, t1, piy, rep);
    alu.bias(t2, t2, piz, rep);
    sync.barrier<PIPE_V>();
    alu.sub(t0, t0, t3, rep);
    alu.sub(t1, t1, t4, rep);
    alu.sub(t2, t2, t5, rep);
    sync.barrier<PIPE_V>();
    alu.mul(t0, t0, t0, rep);
    alu.mul(t1, t1, t1, rep);
    alu.mul(t2, t2, t2, rep);
    sync.barrier<PIPE_V>();
    alu.add(ws + S, t0, t1, rep);
    sync.barrier<PIPE_V>();
    alu.add(ws + S, ws + S, t2, rep);
    sync.barrier<PIPE_V>();
    if (do_sqrt) {
        alu.sqrt_v(ws, ws + S, rep);
    }
    alu.cmp_lt(ub_ptr<uint8_t>(mask_out), ws + S, rc_hi, rep);
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
    uint64_t any = 0ULL;
    for (uint8_t r = 0; r < rep; ++r) {
        any |= mask_out[r];
    }
    return any != 0ULL;
}

__aicore__ NL_SEC_COLD bool sterbenz_batch_eval_1vsN(
    __ubuf__ float* ws, __ubuf__ uint64_t* mask_out,
    float pix, float piy, float piz,
    __ubuf__ float* pjx, __ubuf__ float* pjy, __ubuf__ float* pjz,
    __ubuf__ float* neg_pjx, __ubuf__ float* neg_pjy, __ubuf__ float* neg_pjz,
    const float* L, const float* inv, bool is_diag,
    float rc_hi, uint8_t rep, bool do_sqrt) {
    VectorAlu alu;
    PipeSync sync;
    int32_t S = nl_i32(rep) * 64;
    __ubuf__ float* dpx = ws + 5 * S;
    __ubuf__ float* dpy = ws + 6 * S;
    __ubuf__ float* dpz = ws + 7 * S;
    __ubuf__ float* t0 = ws + 8 * S;
    __ubuf__ float* t1 = ws + 9 * S;
    __ubuf__ float* t2 = ws + 10 * S;
    alu.mask_full();
    alu.bias(dpx, neg_pjx, pix, rep);
    alu.bias(dpy, neg_pjy, piy, rep);
    alu.bias(dpz, neg_pjz, piz, rep);
    sync.barrier<PIPE_V>();
    if (is_diag) {
        sterbenz_shift_diag(ws, L, inv, rep);
    } else {
        sterbenz_shift_gen(ws, L, inv, rep);
    }
    alu.max_s(dpx, t0, 0.0f, rep);
    alu.max_s(dpy, t1, 0.0f, rep);
    alu.max_s(dpz, t2, 0.0f, rep);
    alu.min_s(ws + 11 * S, t0, 0.0f, rep);
    alu.min_s(ws + 12 * S, t1, 0.0f, rep);
    alu.min_s(ws + 13 * S, t2, 0.0f, rep);
    sync.barrier<PIPE_V>();
    alu.scale(t0, dpx, -1.0f, rep);
    alu.scale(t1, dpy, -1.0f, rep);
    alu.scale(t2, dpz, -1.0f, rep);
    return sterbenz_finish_d2_mask(ws, mask_out, pix, piy, piz, pjx, pjy, pjz, rc_hi, rep, do_sqrt);
}

}

#endif
