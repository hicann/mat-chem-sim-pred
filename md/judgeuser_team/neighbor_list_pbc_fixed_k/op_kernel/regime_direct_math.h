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

namespace NsDirectMath {

template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(uint64_t base, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(base + static_cast<uint64_t>(byteOff));
}

__aicore__ inline void SplitScalarF32(float a, float& hi, float& lo)
{
    float p = 4097.0f * a;
    hi = p - (p - a);
    lo = a - hi;
}

__aicore__ inline void LoadGmToUb(__ubuf__ void* dst, __gm__ void* src, uint32_t bytes)
{
    set_mov_pad_val(0ULL);
    copy_gm_to_ubuf_align_b32(dst, src, 0, 1U, bytes, 0U, 0U, 0U, 0U);
}

__aicore__ inline void StoreRowsUbToGm(__gm__ void* dst, __ubuf__ void* src, uint32_t R, uint32_t K, uint32_t K_ub)
{
    if ((K & 7U) == 0U && K == K_ub) {
        copy_ubuf_to_gm(dst, src, 0, 1U, static_cast<uint16_t>((R * K) >> 3U), 0U, 0U);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, static_cast<uint16_t>(R), K * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void CompactB32(__ubuf__ void* dst, __ubuf__ void* src, __ubuf__ uint32_t* mask)
{
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<__ubuf__ uint32_t*>(src),
              mask, 1U, 1U, 0U, 8U, 0U);
}

__aicore__ inline void VecTwoSum(
    __ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* b,
    __ubuf__ float* t1, __ubuf__ float* t2, uint8_t rep)
{
    vadd(s, a, b, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, s, a, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t2, s, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(e, b, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, a, t2, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(e, t1, e, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecTwoDiff(
    __ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* b,
    __ubuf__ float* t1, __ubuf__ float* t2, uint8_t rep)
{
    vsub(s, a, b, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, s, a, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t2, s, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(e, b, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, a, t2, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e, t1, e, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecFastTwoSum(
    __ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* b, uint8_t rep)
{
    vadd(s, a, b, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e, s, a, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e, b, e, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecDSSubFast(
    __ubuf__ float* ch, __ubuf__ float* cl, __ubuf__ float* ah, __ubuf__ float* al,
    __ubuf__ float* bh, __ubuf__ float* bl, __ubuf__ float* t0, __ubuf__ float* t1,
    __ubuf__ float* t2, __ubuf__ float* t3, uint8_t rep)
{
    vsub(t0, ah, bh, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(t3, al, bl, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, t0, ah, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t2, t0, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(cl, bh, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, ah, t2, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, t1, cl, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(t3, t1, t3, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    VecFastTwoSum(ch, cl, t0, t3, rep);
}

__aicore__ inline void VecExactSqNoNorm(
    __ubuf__ float* sqh, __ubuf__ float* sql, __ubuf__ float* vh, __ubuf__ float* vl,
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, __ubuf__ float* t3,
    __ubuf__ float* t4, uint8_t rep)
{
    vmuls(t0, vh, 4097.0f, rep, 1U, 1U, 8U, 8U);
    vmul(sqh, vh, vh, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(sql, vh, vl, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(t4, vl, vl, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t2, t0, vh, rep, 1U, 1U, 1U, 8U, 8U, 8U); vmuls(sql, sql, 2.0f, rep, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t1, t0, t2, rep, 1U, 1U, 1U, 8U, 8U, 8U); vadd(sql, sql, t4, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t2, vh, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmul(t3, t1, t1, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(t4, t1, t2, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(t0, t2, t2, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(t3, t3, sqh, rep, 1U, 1U, 1U, 8U, 8U, 8U); vmuls(t4, t4, 2.0f, rep, 1U, 1U, 8U, 8U);
    vadd(sql, sql, t0, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(t3, t3, t4, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(sql, t3, sql, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void ComputeGeneralInv3(const float* b, float* inv32)
{
    float c00 = b[4] * b[8] - b[5] * b[7], c01 = b[5] * b[6] - b[3] * b[8], c02 = b[3] * b[7] - b[4] * b[6];
    float c10 = b[2] * b[7] - b[1] * b[8], c11 = b[0] * b[8] - b[2] * b[6], c12 = b[1] * b[6] - b[0] * b[7];
    float c20 = b[1] * b[5] - b[2] * b[4], c21 = b[2] * b[3] - b[0] * b[5], c22 = b[0] * b[4] - b[1] * b[3];
    float invDet = 1.0f / (b[0] * c00 + b[1] * c01 + b[2] * c02);
    inv32[0] = c00 * invDet; inv32[1] = c10 * invDet; inv32[2] = c20 * invDet;
    inv32[3] = c01 * invDet; inv32[4] = c11 * invDet; inv32[5] = c21 * invDet;
    inv32[6] = c02 * invDet; inv32[7] = c12 * invDet; inv32[8] = c22 * invDet;
}

__aicore__ inline void ComputeLowerTriInv3(const float* b, float* inv32)
{
    float i00 = 1.0f / b[0];
    float i11 = 1.0f / b[4];
    float i22 = 1.0f / b[8];
    float i10 = -b[3] * i00 * i11;
    float i21 = -b[7] * i11 * i22;
    float i20 = -(b[6] * i00 + b[7] * i10) * i22;
    inv32[0] = i00; inv32[1] = 0.0f; inv32[2] = 0.0f;
    inv32[3] = i10; inv32[4] = i11;  inv32[5] = 0.0f;
    inv32[6] = i20; inv32[7] = i21;  inv32[8] = i22;
}

__aicore__ inline void VecMatMul3GeneralPtrs(
    __ubuf__ float* outA[3], __ubuf__ float* inA[3],
    __ubuf__ float* u0, __ubuf__ float* u1, float* M, uint8_t rep)
{
    for (int c = 0; c < 3; ++c) {
        float m0 = M[0 * 3 + c];
        float m1 = M[1 * 3 + c];
        float m2 = M[2 * 3 + c];
        vmuls(outA[c], inA[0], m0, rep, 1U, 1U, 8U, 8U);
        vmuls(u0, inA[1], m1, rep, 1U, 1U, 8U, 8U);
        vmuls(u1, inA[2], m2, rep, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(outA[c], outA[c], u0, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(outA[c], outA[c], u1, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void VecMatMul3Ptrs(
    __ubuf__ float* outA[3], __ubuf__ float* inA[3],
    __ubuf__ float* u0, __ubuf__ float* u1, __ubuf__ float* u2,
    float* M, bool isOrtho, bool isLowerTri, uint8_t rep)
{
    if (isOrtho) {
        float m0 = M[0], m4 = M[4], m8 = M[8];
        vmuls(outA[0], inA[0], m0, rep, 1U, 1U, 8U, 8U);
        vmuls(outA[1], inA[1], m4, rep, 1U, 1U, 8U, 8U);
        vmuls(outA[2], inA[2], m8, rep, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        return;
    }
    if (!isLowerTri) {
        VecMatMul3GeneralPtrs(outA, inA, u0, u1, M, rep);
        return;
    }
    float m0 = M[0], m3 = M[3], m6 = M[6], m4 = M[4], m7 = M[7], m8 = M[8];
    vmuls(outA[0], inA[0], m0, rep, 1U, 1U, 8U, 8U);
    vmuls(u0, inA[1], m3, rep, 1U, 1U, 8U, 8U);
    vmuls(u1, inA[2], m6, rep, 1U, 1U, 8U, 8U);
    vmuls(outA[1], inA[1], m4, rep, 1U, 1U, 8U, 8U);
    vmuls(u2, inA[2], m7, rep, 1U, 1U, 8U, 8U);
    vmuls(outA[2], inA[2], m8, rep, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(outA[0], outA[0], u0, rep, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(outA[1], outA[1], u2, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(outA[0], outA[0], u1, rep, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecLowerTriShiftDSMul(
    __ubuf__ float* nA[3], __ubuf__ float* sh2, __ubuf__ float* seA[3],
    __ubuf__ float* q00, __ubuf__ float* q11, __ubuf__ float* t0, __ubuf__ float* t1,
    __ubuf__ float* t2, __ubuf__ float* t3, __ubuf__ float* t4, __ubuf__ float* u3,
    float* Bh, float* Bl, uint8_t repN)
{
    float bh0 = Bh[0], bh3 = Bh[3], bh6 = Bh[6], bh4 = Bh[4], bh7 = Bh[7], bh8 = Bh[8];
    float bl0 = Bl[0], bl3 = Bl[3], bl6 = Bl[6], bl4 = Bl[4], bl7 = Bl[7], bl8 = Bl[8];
    vmuls(q00, nA[0], bh0, repN, 1U, 1U, 8U, 8U);
    vmuls(t0, nA[1], bh3, repN, 1U, 1U, 8U, 8U);
    vmuls(t1, nA[2], bh6, repN, 1U, 1U, 8U, 8U);
    vmuls(q11, nA[1], bh4, repN, 1U, 1U, 8U, 8U);
    vmuls(t2, nA[2], bh7, repN, 1U, 1U, 8U, 8U);
    vmuls(sh2, nA[2], bh8, repN, 1U, 1U, 8U, 8U);
    vmuls(seA[0], nA[0], bl0, repN, 1U, 1U, 8U, 8U);
    vmuls(t3, nA[1], bl3, repN, 1U, 1U, 8U, 8U);
    vmuls(t4, nA[2], bl6, repN, 1U, 1U, 8U, 8U);
    vmuls(seA[1], nA[1], bl4, repN, 1U, 1U, 8U, 8U);
    vmuls(u3, nA[2], bl7, repN, 1U, 1U, 8U, 8U);
    vmuls(seA[2], nA[2], bl8, repN, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecLowerTriShiftDSAccum(
    __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    __ubuf__ float* q00, __ubuf__ float* q11, __ubuf__ float* q8, __ubuf__ float* q9,
    __ubuf__ float* q10, __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2,
    __ubuf__ float* t3, __ubuf__ float* t4, __ubuf__ float* u0, __ubuf__ float* u1,
    __ubuf__ float* u2, __ubuf__ float* u3, uint8_t repN)
{
    vadd(q8, q00, t0, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(shA[1], q11, t2, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(seA[0], seA[0], t3, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(seA[1], seA[1], u3, repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(u0, q8, q00, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(u2, shA[1], q11, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(seA[0], seA[0], t4, repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(u1, q8, u0, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(q9, t0, u0, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(u3, shA[1], u2, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(q10, t2, u2, repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(u0, q00, u1, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(u2, q11, u3, repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(q9, u0, q9, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(q10, u2, q10, repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(seA[0], seA[0], q9, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(seA[1], seA[1], q10, repN, 1U, 1U, 1U, 8U, 8U, 8U);
    VecTwoSum(shA[0], u0, q8, t1, u1, u2, repN);
    vadd(seA[0], seA[0], u0, repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void VecGeneralShiftDS(
    __ubuf__ float* nA[3], __ubuf__ float* shA[3], __ubuf__ float* seA[3],
    __ubuf__ float* w[10], float* Bh, float* Bl, uint8_t repN)
{
    for (int c = 0; c < 3; ++c) {
        float bh0 = Bh[0 * 3 + c], bh1 = Bh[1 * 3 + c], bh2 = Bh[2 * 3 + c];
        float bl0 = Bl[0 * 3 + c], bl1 = Bl[1 * 3 + c], bl2 = Bl[2 * 3 + c];
        vmuls(w[2], nA[0], bh0, repN, 1U, 1U, 8U, 8U);
        vmuls(w[3], nA[1], bh1, repN, 1U, 1U, 8U, 8U);
        vmuls(w[4], nA[2], bh2, repN, 1U, 1U, 8U, 8U);
        vmuls(seA[c], nA[0], bl0, repN, 1U, 1U, 8U, 8U);
        vmuls(w[7], nA[1], bl1, repN, 1U, 1U, 8U, 8U);
        vmuls(w[8], nA[2], bl2, repN, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(seA[c], seA[c], w[7], repN, 1U, 1U, 1U, 8U, 8U, 8U);
        VecTwoSum(w[5], w[6], w[2], w[3], w[0], w[1], repN);
        vadd(seA[c], seA[c], w[8], repN, 1U, 1U, 1U, 8U, 8U, 8U);
        VecTwoSum(shA[c], w[9], w[5], w[4], w[0], w[1], repN);
        vadd(w[6], w[6], w[9], repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(seA[c], seA[c], w[6], repN, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void InitDeintAndRampBase(uint64_t ubBase, uint32_t deintOff, uint32_t rampOff, bool nGt64)
{
    __ubuf__ uint64_t* mx = UbPtr<uint64_t>(ubBase, deintOff + 0U);
    __ubuf__ uint64_t* my = UbPtr<uint64_t>(ubBase, deintOff + 64U);
    __ubuf__ uint64_t* mz = UbPtr<uint64_t>(ubBase, deintOff + 128U);
    constexpr uint64_t P01 = 0x9249249249249249ULL;
    constexpr uint64_t P20 = 0x4924924924924924ULL;
    constexpr uint64_t P12 = 0x2492492492492492ULL;
    mx[0] = P01; mx[1] = P20; mx[2] = P12;
    my[0] = P12; my[1] = P01; my[2] = P20;
    mz[0] = P20; mz[1] = P12; mz[2] = P01;
    if (nGt64) {
        mx[3] = P01; mx[4] = P20; mx[5] = P12;
        my[3] = P12; my[4] = P01; my[5] = P20;
        mz[3] = P20; mz[4] = P12; mz[5] = P01;
    }
    __ubuf__ uint64_t* ir = UbPtr<uint64_t>(ubBase, rampOff);
    ir[0] = 0x0000000100000000ULL; ir[1] = 0x0000000300000002ULL;
    ir[2] = 0x0000000500000004ULL; ir[3] = 0x0000000700000006ULL;
}

__aicore__ inline void BuildIdxRampVec(uint64_t ubBase, uint32_t rampOff, bool padGt64)
{
    __ubuf__ int32_t* iri = UbPtr<int32_t>(ubBase, rampOff);
    set_mask_count();
    set_vector_mask(0ULL, 8ULL);
    vadds(iri + 8, iri, static_cast<int32_t>(8), 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 16ULL);
    vadds(iri + 16, iri, static_cast<int32_t>(16), 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 32ULL);
    vadds(iri + 32, iri, static_cast<int32_t>(32), 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if (padGt64) {
        vadds(iri + 64, iri, static_cast<int32_t>(64), 1U, 1U, 1U, 8U, 8U);
    }
}

} // namespace NsDirectMath
