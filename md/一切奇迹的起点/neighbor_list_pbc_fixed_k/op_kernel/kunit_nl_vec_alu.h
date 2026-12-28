/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_VEC_ALU_H
#define QIJI_NL_KUNIT_VEC_ALU_H

#include "kunit_nl_types.h"

namespace qiji_nl_pbc {

class VectorAlu {
public:
    __aicore__ __attribute__((always_inline)) inline void mask_norm() const {
        set_mask_norm();
    }

    __aicore__ __attribute__((always_inline)) inline void mask_count() const {
        set_mask_count();
    }

    __aicore__ __attribute__((always_inline)) inline void set_mask(uint64_t hi, uint64_t lo) const {
        set_mask_norm();
        set_vector_mask(hi, lo);
    }

    __aicore__ __attribute__((always_inline)) inline void mask_full() const {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    }

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline void set_cmp(__ubuf__ T* ptr) const {
        set_cmpmask(ptr);
    }

    __aicore__ __attribute__((always_inline)) inline uint64_t popcnt(uint64_t x) const {
        return bcnt1(x);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void add(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep) const {
        vadd(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void sub(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep) const {
        vsub(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void mul(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep) const {
        vmul(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void mla(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep) const {
        vmla(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8);
    }

    template <typename T, typename R, typename DR, typename AR, typename BR>
    __aicore__ __attribute__((always_inline)) inline void vmax_op_s(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep, DR dr, AR ar, BR br) const {
        vmax(d, a, b, nl_u8(rep), 1, 1, 1, nl_u8(dr), nl_u8(ar), nl_u8(br));
    }

    template <typename T, typename R, typename DR, typename AR, typename BR>
    __aicore__ __attribute__((always_inline)) inline void vmin_op_s(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep, DR dr, AR ar, BR br) const {
        vmin(d, a, b, nl_u8(rep), 1, 1, 1, nl_u8(dr), nl_u8(ar), nl_u8(br));
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void band(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep) const {
        vand(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void bor(
        __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R rep) const {
        vor(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8);
    }

    template <typename D, typename A, typename B, typename R>
    __aicore__ __attribute__((always_inline)) inline void select(
        D d, A a, B b, R rep, uint8_t mode) const {
        vsel(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 8, mode);
    }

    template <typename D, typename A, typename B, typename R>
    __aicore__ __attribute__((always_inline)) inline void select_m1(
        D d, A a, B b, R rep, uint8_t mode) const {
        vsel(d, a, b, nl_u8(rep), 1, 1, 1, 8, 8, 1, mode);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void scale(
        __ubuf__ T* d, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vmuls(d, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void bias(
        __ubuf__ T* d, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vadds(d, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void axpy(
        __ubuf__ T* d, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vaxpy(d, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void max_s(
        __ubuf__ T* d, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vmaxs(d, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void min_s(
        __ubuf__ T* d, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vmins(d, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename D, typename S, typename H, typename R>
    __aicore__ __attribute__((always_inline)) inline void shl(
        D d, S x, H h, R rep) const {
        vshl(d, x, h, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void fill(
        __ubuf__ T* d, T c, R rep) const {
        T sval = c;
        vector_dup(d, sval, nl_u8(rep), 1, 1, 8, 0);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void abs_v(
        __ubuf__ T* d, __ubuf__ T* x, R rep) const {
        vabs(d, x, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void sqrt_v(
        __ubuf__ T* d, __ubuf__ T* x, R rep) const {
        vsqrt(d, x, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void cmp_lt(
        __ubuf__ uint8_t* m, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vcmpvs_lt(m, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void cmp_le(
        __ubuf__ uint8_t* m, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vcmpvs_le(m, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename T, typename R>
    __aicore__ __attribute__((always_inline)) inline void cmp_gt(
        __ubuf__ uint8_t* m, __ubuf__ T* x, T c, R rep) const {
        T sval = c;
        vcmpvs_gt(m, x, sval, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename R>
    __aicore__ __attribute__((always_inline)) inline void rint_f(
        __ubuf__ float* d, __ubuf__ float* x, R rep) const {
        vconv_f322f32r(d, x, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename D, typename S, typename R>
    __aicore__ __attribute__((always_inline)) inline void rint_s(D d, S x, R rep) const {
        vconv_f322s32r(d, x, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename D, typename S, typename R>
    __aicore__ __attribute__((always_inline)) inline void floor_s(D d, S x, R rep) const {
        vconv_f322s32f(d, x, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename D, typename S, typename R>
    __aicore__ __attribute__((always_inline)) inline void i32_to_f32(D d, S x, R rep) const {
        vconv_s322f32(d, x, nl_u8(rep), 1, 1, 8, 8);
    }

    template <typename D, typename A>
    __aicore__ __attribute__((always_inline)) inline void merge4(D d, A a, uint64_t l, uint64_t c) const {
        vmrgsort4(d, a, l, c);
    }

    __aicore__ __attribute__((always_inline)) inline void gather_u32(
        __ubuf__ uint32_t* d, __ubuf__ uint32_t* o, uint32_t b, uint8_t dr, uint8_t rep) const {
        vgather(d, o, b, dr, rep);
    }

    __aicore__ __attribute__((always_inline)) inline void compact_u32(
        __ubuf__ uint32_t* d, __ubuf__ uint32_t* a, __ubuf__ uint32_t* b,
        uint8_t rep, uint16_t sb, uint8_t p, uint8_t s0, uint8_t s1) const {
        vreducev2(d, a, b, rep, sb, p, s0, s1);
    }

    __aicore__ __attribute__((always_inline)) inline void bitsort(
        __ubuf__ float* d, __ubuf__ float* k, __ubuf__ uint32_t* v, uint8_t rep) const {
        vbitsort(d, k, v, rep);
    }
};

}

#endif
