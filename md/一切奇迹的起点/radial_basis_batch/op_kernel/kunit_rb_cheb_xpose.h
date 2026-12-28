/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kunit_rb_types.h"

namespace qiji_rb_eval {

#ifdef __DAV_C220_VEC__

template <bool COMPUTE_T8 = false>
__aicore__ __attribute__((always_inline)) inline void ExpandRbCheb8ZeroConflict(
    __ubuf__ float* u[8],
    __ubuf__ float* tBuf,
    __ubuf__ float* tmpB,
    __ubuf__ float* tmpB2,
    uint8_t rep)
{
    float negOne = -1.0f;
    float negTwo = -2.0f;

    vmul(u[1], tBuf, u[0], rep, 1, 1, 1, 8, 8, 8);
    vmul(tmpB, tBuf, tBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(tBuf, tmpB, negTwo, rep, 1, 1, 8, 8);
    vadds(tmpB, tmpB, negOne, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(u[2], tmpB, u[0], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[3], tBuf, u[1], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[5], tBuf, tBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(u[4], tBuf, u[2], rep, 1, 1, 1, 8, 8, 8);
    vadds(tmpB, u[5], negOne, rep, 1, 1, 8, 8);
    vadds(tmpB2, u[5], negTwo, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vsub(u[4], u[4], u[0], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[5], tmpB, u[1], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[6], tmpB2, u[2], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[7], tmpB2, u[3], rep, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_T8) {
        vmul(tBuf, tmpB2, tmpB2, rep, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vadd(u[6], u[6], u[0], rep, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_T8) {
        vadds(tBuf, tBuf, negTwo, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ExpandRbCheb8To16Fast(
    __ubuf__ float* u[16],
    __ubuf__ float* t8,
    uint8_t rep)
{
    vmul(u[8], t8, u[0], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[9], t8, u[1], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[10], t8, u[2], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[11], t8, u[3], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[12], t8, u[4], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[13], t8, u[5], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[14], t8, u[6], rep, 1, 1, 1, 8, 8, 8);
    vmul(u[15], t8, u[7], rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(u[8], u[8], u[6], rep, 1, 1, 1, 8, 8, 8);
    vadd(u[9], u[9], u[5], rep, 1, 1, 1, 8, 8, 8);
    vadd(u[10], u[10], u[4], rep, 1, 1, 1, 8, 8, 8);
    vadd(u[11], u[11], u[3], rep, 1, 1, 1, 8, 8, 8);
    vadd(u[12], u[12], u[2], rep, 1, 1, 1, 8, 8, 8);
    vadd(u[13], u[13], u[1], rep, 1, 1, 1, 8, 8, 8);
    vadd(u[14], u[14], u[0], rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void SetRbDstVaNb8(__ubuf__ float* outAos)
{
    uint64_t dstVA0[8];
    uint64_t dstVA1[8];
    for (int32_t j = 0; j < 4; ++j) {
        dstVA0[2 * j] = reinterpret_cast<uint64_t>(outAos + j * 8);
        dstVA0[2 * j + 1] = reinterpret_cast<uint64_t>(outAos + (8 + j) * 8);
        dstVA1[2 * j] = reinterpret_cast<uint64_t>(outAos + (4 + j) * 8);
        dstVA1[2 * j + 1] = reinterpret_cast<uint64_t>(outAos + (12 + j) * 8);
    }
    set_va_reg_sb(VA0, dstVA0);
    set_va_reg_sb(VA1, dstVA1);
}

__aicore__ __attribute__((always_inline)) inline void SetRbSrcVaNb8(__ubuf__ float* u[8])
{
    uint64_t srcVA2[8];
    uint64_t srcVA3[8];
    for (int32_t r = 0; r < 8; ++r) {
        srcVA2[r] = reinterpret_cast<uint64_t>(u[r]);
        srcVA3[r] = reinterpret_cast<uint64_t>(u[r] + 8);
    }
    set_va_reg_sb(VA2, srcVA2);
    set_va_reg_sb(VA3, srcVA3);
}

__aicore__ __attribute__((always_inline)) inline void TransposeRbSoaToAosF32Nb8(
    __ubuf__ float* outAos,
    __ubuf__ float* u[8],
    uint8_t rep16)
{
    SetRbDstVaNb8(outAos);
    SetRbSrcVaNb8(u);
    const uint16_t dstStride = (rep16 == 1) ? 0 : 16;
    const uint16_t srcStride = (rep16 == 1) ? 0 : 2;
    scatter_vnchwconv_b32(VA0, VA2, rep16, dstStride, srcStride);
}

__aicore__ __attribute__((always_inline)) inline void TransposeRbSoaToAosF32Nb16(
    __ubuf__ float* outAos,
    __ubuf__ float* u[16],
    uint8_t rep8)
{
    uint64_t dstVA0[8];
    uint64_t dstVA1[8];
    uint64_t srcVA2[8];
    uint64_t srcVA3[8];
    for (int32_t j = 0; j < 4; ++j) {
        dstVA0[2 * j] = reinterpret_cast<uint64_t>(outAos + j * 16);
        dstVA0[2 * j + 1] = reinterpret_cast<uint64_t>(outAos + j * 16 + 8);
        dstVA1[2 * j] = reinterpret_cast<uint64_t>(outAos + (4 + j) * 16);
        dstVA1[2 * j + 1] = reinterpret_cast<uint64_t>(outAos + (4 + j) * 16 + 8);
    }
    for (int32_t r = 0; r < 8; ++r) {
        srcVA2[r] = reinterpret_cast<uint64_t>(u[r]);
        srcVA3[r] = reinterpret_cast<uint64_t>(u[8 + r]);
    }
    set_va_reg_sb(VA0, dstVA0);
    set_va_reg_sb(VA1, dstVA1);
    set_va_reg_sb(VA2, srcVA2);
    set_va_reg_sb(VA3, srcVA3);
    const uint16_t dstStride = (rep8 == 1) ? 0 : 16;
    const uint16_t srcStride = (rep8 == 1) ? 0 : 1;
    scatter_vnchwconv_b32(VA0, VA2, rep8, dstStride, srcStride);
}

__aicore__ __attribute__((always_inline)) inline void TransposeRbSoaToAosF16Nb16(
    __ubuf__ half* outAos,
    __ubuf__ half* u[16],
    uint8_t rep16)
{
    uint64_t dstVA0[8];
    uint64_t dstVA1[8];
    uint64_t srcVA2[8];
    uint64_t srcVA3[8];
    for (int32_t j = 0; j < 8; ++j) {
        dstVA0[j] = reinterpret_cast<uint64_t>(outAos + j * 16);
        dstVA1[j] = reinterpret_cast<uint64_t>(outAos + (8 + j) * 16);
        srcVA2[j] = reinterpret_cast<uint64_t>(u[j]);
        srcVA3[j] = reinterpret_cast<uint64_t>(u[8 + j]);
    }
    set_va_reg_sb(VA0, dstVA0);
    set_va_reg_sb(VA1, dstVA1);
    set_va_reg_sb(VA2, srcVA2);
    set_va_reg_sb(VA3, srcVA3);
    const uint16_t dstStride = (rep16 == 1) ? 0 : 16;
    const uint16_t srcStride = (rep16 == 1) ? 0 : 1;
    scatter_vnchwconv_b16(VA0, VA2, rep16, dstStride, srcStride);
}

#endif

}
