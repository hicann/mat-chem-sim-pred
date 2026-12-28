/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsRadialBasis {

__aicore__ inline void EnvEstrinP5(
    __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3, __ubuf__ float* p4, __ubuf__ float* p7,
    __ubuf__ float* s0E, __ubuf__ float* s1O, __ubuf__ float* s2E, __ubuf__ uint16_t* posMskPtr, uint8_t reps)
{
    vmul(p4, p4, p4, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s2E, s0E, s0E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVmuls(p1, s0E, kCs3_1, reps);
    RbfVmuls(p3, s0E, kCs3_3, reps);
    RbfVmuls(p7, s0E, kCq3_1, reps);
    RbfVmuls(s1O, s0E, kCq3_3, reps);
    pipe_barrier(PIPE_V);
    vmul(p4, p4, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVadds(p1, p1, kCs3_0, reps);
    RbfVadds(p3, p3, kCs3_2, reps);
    RbfVadds(p7, p7, kCq3_0, reps);
    RbfVadds(s1O, s1O, kCq3_2, reps);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(p4), reinterpret_cast<__ubuf__ uint16_t*>(p4),
         posMskPtr, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(p1, p3, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(p7, s1O, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void EnvEstrinP4(
    __ubuf__ float* p0, __ubuf__ float* p1, __ubuf__ float* p3, __ubuf__ float* p4, __ubuf__ float* p5,
    __ubuf__ float* p7, __ubuf__ float* s0E, __ubuf__ float* s1O, __ubuf__ float* s2E, __ubuf__ float* s3O,
    __ubuf__ uint16_t* posMskPtr, uint8_t reps)
{
    vmul(p4, p4, p4, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s2E, s0E, s0E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVmuls(p1, s0E, kCs4_1, reps);
    RbfVmuls(p3, s0E, kCs4_3, reps);
    RbfVmuls(p7, s0E, kCq4_1, reps);
    RbfVmuls(s1O, s0E, kCq4_3, reps);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(p4), reinterpret_cast<__ubuf__ uint16_t*>(p4),
         posMskPtr, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p0, s2E, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVadds(p1, p1, kCs4_0, reps);
    RbfVadds(p3, p3, kCs4_2, reps);
    RbfVadds(p7, p7, kCq4_0, reps);
    RbfVadds(s1O, s1O, kCq4_2, reps);
    pipe_barrier(PIPE_V);
    vmla(p1, p3, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(p7, s1O, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVmuls(p5, p0, kCs4_4, reps);
    RbfVmuls(s3O, p0, kCq4_4, reps);
    pipe_barrier(PIPE_V);
    vadd(p1, p1, p5, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(p7, p7, s3O, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void EnvPowInt(
    __ubuf__ float* p2, __ubuf__ float* p4, const AscendC::LocalTensor<float>& envTensor,
    uint8_t reps, int32_t absP)
{
    if (absP == 5) {
        vmul(p4, p4, p4, reps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vmul(p4, p4, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        return;
    }
    if (absP == 4) {
        vmul(p4, p4, p4, reps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        return;
    }
    AscendC::Duplicate(envTensor, 1.0f, static_cast<int32_t>(reps) * 64);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    for (int32_t e = absP; e > 0; e >>= 1) {
        if ((e & 1) != 0) {
            vmul(p4, p4, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
        if ((e >> 1) > 0) {
            vmul(p2, p2, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline void EnvEstrinGen(
    __ubuf__ float* p0, __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3, __ubuf__ float* p4,
    __ubuf__ float* p5, __ubuf__ float* p7, __ubuf__ float* s0E, __ubuf__ float* s1O, __ubuf__ float* s2E,
    __ubuf__ float* s3O, __ubuf__ uint16_t* posMskPtr, const AscendC::LocalTensor<float>& envTensor,
    uint8_t reps, int32_t absP)
{
    EnvPowInt(p2, p4, envTensor, reps, absP);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(p4), reinterpret_cast<__ubuf__ uint16_t*>(p4),
         posMskPtr, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s2E, s0E, s0E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVmuls(p1, s0E, kCs5_1, reps);
    RbfVmuls(p3, s0E, kCs5_3, reps);
    RbfVmuls(p5, s0E, kCs5_5, reps);
    RbfVmuls(p7, s0E, kCq5_1, reps);
    RbfVmuls(s1O, s0E, kCq5_3, reps);
    RbfVmuls(s3O, s0E, kCq5_5, reps);
    pipe_barrier(PIPE_V);
    vmul(p0, s2E, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    RbfVadds(p1, p1, kCs5_0, reps);
    RbfVadds(p3, p3, kCs5_2, reps);
    RbfVadds(p5, p5, kCs5_4, reps);
    RbfVadds(p7, p7, kCq5_0, reps);
    RbfVadds(s1O, s1O, kCq5_2, reps);
    RbfVadds(s3O, s3O, kCq5_4, reps);
    pipe_barrier(PIPE_V);
    vmla(p1, p3, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(p7, s1O, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p5, p5, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s3O, s3O, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(p1, p1, p5, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(p7, p7, s3O, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RawOverlappedEnvEstrinF1D2(
    __ubuf__ float* p0, __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3,
    __ubuf__ float* p4, __ubuf__ float* p5, __ubuf__ float* p6, __ubuf__ float* p7,
    __ubuf__ float* s0E, __ubuf__ float* s1O, __ubuf__ float* s2E, __ubuf__ float* s3O, __ubuf__ float* s4E,
    __ubuf__ float* ubDPtr, __ubuf__ int32_t* ubIdxPtr,
    const AscendC::LocalTensor<float>& envTensor,
    uint8_t reps, int32_t pOrder, float r_c, float r_min, float negSpInvRc, float invSpan)
{
    auto* negIdxPtr = reinterpret_cast<__ubuf__ int32_t*>(p3);
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(s4E);
    vmins(p0, ubDPtr, r_c, reps, 1U, 1U, 8U, 8U);
    vshr(negIdxPtr, ubIdxPtr, 31, reps, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmaxs(p0, p0, r_min, reps, 1U, 1U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(negIdxPtr), reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadds(p2, p0, -r_c, reps, 1U, 1U, 8U, 8U);
    vadds(p5, p0, -r_min, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmuls(p2, p2, negSpInvRc, reps, 1U, 1U, 8U, 8U);
    vmuls(p0, p5, invSpan, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(p4, p2, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s0E, p0, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (pOrder == 5) {
        EnvEstrinP5(p1, p2, p3, p4, p7, s0E, s1O, s2E, posMskPtr, reps);
    } else if (pOrder == 4) {
        EnvEstrinP4(p0, p1, p3, p4, p5, p7, s0E, s1O, s2E, s3O, posMskPtr, reps);
    } else {
        EnvEstrinGen(p0, p1, p2, p3, p4, p5, p7, s0E, s1O, s2E, s3O, posMskPtr,
                     envTensor, reps, (pOrder < 0) ? -pOrder : pOrder);
    }
    vmul(p0, p4, p1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s1O, s0E, p7, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RawExpandNb8NdSafe(
    __ubuf__ float* p0, __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3,
    __ubuf__ float* p4, __ubuf__ float* p5, __ubuf__ float* p6, __ubuf__ float* p7,
    __ubuf__ float* s0E, __ubuf__ float* s1O, __ubuf__ float* s2E, __ubuf__ float* s3O, __ubuf__ float* s4E,
    uint8_t reps)
{
    vadds(s3O, s1O, 2.0f, reps, 1U, 1U, 8U, 8U);
    vadds(s0E, s1O, 4.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(p1, s3O, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s1O, s1O, s0E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadds(s0E, s1O, 2.0f, reps, 1U, 1U, 8U, 8U);
    vadds(s3O, s1O, 3.0f, reps, 1U, 1U, 8U, 8U);
    vadds(s4E, s1O, 4.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(p2, s3O, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p3, s0E, p1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s1O, s1O, s4E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadds(s0E, s1O, 2.0f, reps, 1U, 1U, 8U, 8U);
    vadds(s3O, s1O, 2.0f, reps, 1U, 1U, 8U, 8U);
    vadds(s2E, s1O, 3.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(p5, s2E, p1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p7, s0E, p3, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p4, s3O, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p6, s3O, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(p4, p4, p2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(p6, p6, p0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RawExpandNb9To16Super(
    __ubuf__ float* planesBase, uint32_t planeStride,
    __ubuf__ float* s0E, __ubuf__ float* s3O, uint32_t uNb, uint8_t reps)
{
    for (uint32_t grp = 8U; grp < uNb; grp += 4U) {
        const uint32_t end = (grp + 4U < uNb) ? (grp + 4U) : uNb;
        for (uint32_t ch = grp; ch < end; ++ch) {
            vmul(planesBase + ch * planeStride, ((ch & 1U) == 0U) ? s3O : s0E,
                 planesBase + (ch - 4U) * planeStride, reps, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        for (uint32_t ch = grp; ch < end; ++ch) {
            vsub(planesBase + ch * planeStride, planesBase + ch * planeStride,
                 planesBase + (ch - 8U) * planeStride, reps, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
}

}  // namespace NsRadialBasis
