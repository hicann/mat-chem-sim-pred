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

namespace NsDirectSym {

static __aicore__ __attribute__((noinline)) void ComputeGeneralKwShiftDS48(
    __ubuf__ float* kwBase, __ubuf__ float* shHBase, __ubuf__ float* shLBase,
    __ubuf__ float* G5, __ubuf__ float* E0, __ubuf__ float* E1,
    uint32_t strF, float* B, uint8_t reps)
{
    __ubuf__ float* kw[3] = {kwBase, kwBase + strF, kwBase + 2U * strF};
    __ubuf__ float* shH[3] = {shHBase, shHBase + strF, shHBase + 2U * strF};
    __ubuf__ float* shL[3] = {shLBase, shLBase + strF, shLBase + 2U * strF};
    __ubuf__ float* q0 = G5;
    __ubuf__ float* q1 = G5 + strF;
    __ubuf__ float* q2 = G5 + 2U * strF;
    for (int c = 0; c < 3; ++c) {
        float b0 = B[0 * 3 + c], b1 = B[1 * 3 + c], b2 = B[2 * 3 + c];
        vmuls(q0, kw[0], b0, reps, 1U, 1U, 8U, 8U);
        vmuls(q1, kw[1], b1, reps, 1U, 1U, 8U, 8U);
        vmuls(q2, kw[2], b2, reps, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        VecTwoSum(E0, E1, q0, q1, shH[c], shL[c], reps);
        VecTwoSum(shH[c], q0, E0, q2, q1, shL[c], reps);
        vadd(shL[c], E1, q0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void DS48OrthoWrap(
    __ubuf__ float* G0, __ubuf__ float* G2, __ubuf__ float* G3, __ubuf__ float* G5,
    uint32_t strF, float* B, uint8_t reps, uint8_t rep3)
{
    float b0 = B[0], b4 = B[4], b8 = B[8];
    vmuls(G3, G2, b0, reps, 1U, 1U, 8U, 8U);
    vmuls(G3 + strF, G2 + strF, b4, reps, 1U, 1U, 8U, 8U);
    vmuls(G3 + 2U * strF, G2 + 2U * strF, b8, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(G5, G0, G3, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(G2, G5, G0, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void DS48LowerTriAccum(
    __ubuf__ float* G0, __ubuf__ float* G1, __ubuf__ float* G2, __ubuf__ float* G3,
    __ubuf__ float* G4, __ubuf__ float* G5, __ubuf__ float* E0, __ubuf__ float* E1,
    uint32_t strF, uint8_t reps, uint8_t rep3)
{
    __ubuf__ float* q00 = G5;
    __ubuf__ float* q10 = G5 + strF;
    __ubuf__ float* q20 = G5 + 2U * strF;
    __ubuf__ float* q11 = E0;
    __ubuf__ float* q21 = E1;
    __ubuf__ float* tmpH0 = G2;
    __ubuf__ float* tmpL0 = G2 + strF;
    __ubuf__ float* sa0 = G2 + 2U * strF;
    __ubuf__ float* sb0 = G3;
    __ubuf__ float* sa1 = G4;
    __ubuf__ float* shH1 = G3 + strF;
    __ubuf__ float* shL1 = G4 + strF;
    __ubuf__ float* sb1 = G4 + 2U * strF;

    vadd(tmpH0, q00, q10, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(shH1, q11, q21, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(sa0, tmpH0, q00, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(sa1, shH1, q11, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(sb0, tmpH0, sa0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(tmpL0, q10, sa0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(sb1, shH1, sa1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(shL1, q21, sa1, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(sa0, q00, sb0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(sa1, q11, sb1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(E1, tmpH0, q20, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(tmpL0, sa0, tmpL0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(shL1, sa1, shL1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(q00, E1, tmpH0, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(q10, E1, q00, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(sa0, q20, q00, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(G1 + strF, G1 + strF, shL1, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(q00, tmpH0, q10, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(G3), reinterpret_cast<__ubuf__ uint16_t*>(E1),
        reinterpret_cast<__ubuf__ uint16_t*>(E1), reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(sa0, q00, sa0, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(G4, tmpL0, sa0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(G5, G0, G3, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(G1, G1, G4, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(G2, G5, G0, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void DS48LowerTriWrap(
    __ubuf__ float* G0, __ubuf__ float* G1, __ubuf__ float* G2, __ubuf__ float* G3,
    __ubuf__ float* G4, __ubuf__ float* G5, __ubuf__ float* E0, __ubuf__ float* E1,
    uint32_t strF, float* B, uint8_t reps, uint8_t rep3)
{
    float b0 = B[0], b3 = B[3], b6 = B[6];
    float b4 = B[4], b7 = B[7], b8 = B[8];
    vmuls(G5, G2, b0, reps, 1U, 1U, 8U, 8U);
    vmuls(G5 + strF, G2 + strF, b3, reps, 1U, 1U, 8U, 8U);
    vmuls(G5 + 2U * strF, G2 + 2U * strF, b6, reps, 1U, 1U, 8U, 8U);
    vmuls(E0, G2 + strF, b4, reps, 1U, 1U, 8U, 8U);
    vmuls(E1, G2 + 2U * strF, b7, reps, 1U, 1U, 8U, 8U);
    vmuls(G3 + 2U * strF, G2 + 2U * strF, b8, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    DS48LowerTriAccum(G0, G1, G2, G3, G4, G5, E0, E1, strF, reps, rep3);
}

__aicore__ inline void DS48ApplyPbcWrap(
    BoxMeta& meta, __ubuf__ float* G0, __ubuf__ float* G1, __ubuf__ float* G2, __ubuf__ float* G3,
    __ubuf__ float* G4, __ubuf__ float* G5, __ubuf__ float* E0, __ubuf__ float* E1,
    uint32_t strF, uint8_t reps, uint8_t rep3)
{
    VecMatMul3(G2, G0, G5, strF, meta.inv32, meta.isOrtho, meta.isLowerTri, reps);
    vconv_f322f32r(G2, G2, rep3, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (meta.isOrtho) {
        DS48OrthoWrap(G0, G2, G3, G5, strF, meta.B, reps, rep3);
    } else if (meta.isLowerTri) {
        DS48LowerTriWrap(G0, G1, G2, G3, G4, G5, E0, E1, strF, meta.B, reps, rep3);
    } else {
        ComputeGeneralKwShiftDS48(G2, G3, G4, G5, E0, E1, strF, meta.B, reps);
        vsub(G5, G0, G3, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(G1, G1, G4, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vsub(G2, G5, G0, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
    vsub(G4, G5, G2, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(G3, G3, G2, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(G2, G0, G4, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(G2, G2, G3, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(G1, G2, G1, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    VecFastTwoSum(G0, G3, G5, G1, rep3);
}

__aicore__ inline void DS48SquareAndSplit(
    __ubuf__ float* dvH, __ubuf__ float* dvL, __ubuf__ float* vh, __ubuf__ float* vlo,
    __ubuf__ float* sqH, __ubuf__ float* sqL, __ubuf__ uint16_t* pSplitMask, uint8_t rep3)
{
    float two = 2.0f;
    vand(reinterpret_cast<__ubuf__ uint16_t*>(vh),
         reinterpret_cast<__ubuf__ uint16_t*>(dvH), pSplitMask, rep3, 1U, 1U, 1U, 8U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vsub(vlo, dvH, vh, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmul(sqH, dvH, dvH, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(sqL, vh, vh, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dvL, dvH, dvL, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(sqL, sqL, sqH, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dvH, vh, vlo, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(dvL, dvL, two, rep3, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vmul(vlo, vlo, vlo, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(dvH, dvH, two, rep3, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(sqL, sqL, dvH, rep3, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(vlo, vlo, dvL, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(sqL, sqL, vlo, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void DS48SumSquares(
    __ubuf__ float* G0, __ubuf__ float* G1, __ubuf__ float* G2, __ubuf__ float* G3,
    __ubuf__ float* sqH, __ubuf__ float* sqL, __ubuf__ float* E0, __ubuf__ float* E1,
    uint32_t strF, uint8_t reps)
{
    __ubuf__ float* sh0 = sqH;
    __ubuf__ float* sh1 = sqH + strF;
    __ubuf__ float* sh2 = sqH + 2U * strF;
    __ubuf__ float* sl0 = sqL;
    __ubuf__ float* sl1 = sqL + strF;
    __ubuf__ float* sl2 = sqL + 2U * strF;
    __ubuf__ float* s01 = G1;
    __ubuf__ float* e01 = G1 + strF;
    __ubuf__ float* s012 = G1 + 2U * strF;
    __ubuf__ float* e012 = G2;
    __ubuf__ float* lo01 = G2 + strF;
    __ubuf__ float* hiT = G2 + 2U * strF;
    __ubuf__ float* loT = G3;

    vadd(lo01, sl0, sl1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(hiT, sh0, sh1, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(loT, sh0, sh1, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(s01, hiT, loT, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e01, s01, hiT, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(E0, s01, sh2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(E1, s01, sh2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(lo01, lo01, sl2, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e01, loT, e01, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(s012, E0, E1, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e012, s012, E0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(lo01, lo01, e01, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(e012, E1, e012, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(lo01, lo01, e012, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(G0, s012, lo01, reps, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ inline void DS48RefineSqrtAndSelect(
    uint64_t ubBase, __ubuf__ float* d2h, __ubuf__ float* d2l, __ubuf__ float* s0,
    __ubuf__ float* s0h, __ubuf__ float* s0l, __ubuf__ float* p0h, __ubuf__ float* p0l,
    __ubuf__ float* stC, __ubuf__ float* neg2s0, __ubuf__ float* stA, __ubuf__ float* stB,
    __ubuf__ float* negD, uint32_t outValsByteOff, uint32_t validMaskOff, uint8_t reps)
{
    float two = 2.0f;
    vsub(s0l, s0, s0h, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p0h, s0, s0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(p0l, s0h, s0h, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(p0l, p0l, p0h, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(stA, s0h, s0l, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(stB, s0l, s0l, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(stC, d2h, p0h, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmuls(stA, stA, two, reps, 1U, 1U, 8U, 8U);
    vadd(stC, stC, d2l, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    if (validMaskOff != 0U) {
        vand(UbPtr<uint16_t>(ubBase, H_MASK0), UbPtr<uint16_t>(ubBase, H_MASK0),
             UbPtr<uint16_t>(ubBase, validMaskOff), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    vadd(p0l, p0l, stA, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(p0l, p0l, stB, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(stA, stC, p0l, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vdiv(stA, stA, neg2s0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    set_cmpmask(UbPtr<float>(ubBase, H_CONST_NINF)); pipe_barrier(PIPE_V);
    vsub(negD, stA, s0, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsel(UbPtr<float>(ubBase, outValsByteOff), negD, UbPtr<uint8_t>(ubBase, H_MASK0),
         reps, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void DS48CompareAndSqrt(
    uint64_t ubBase, BoxMeta& meta, __ubuf__ float* G0, __ubuf__ float* G1,
    __ubuf__ float* G2, __ubuf__ float* G3, __ubuf__ float* G5,
    uint32_t outValsByteOff, uint32_t validMaskOff, uint32_t strF, uint8_t reps)
{
    __ubuf__ float* d2h = G0, *d2l = G0 + strF, *s0 = G0 + 2U * strF;
    __ubuf__ float* s0h = G1, *s0l = G1 + strF, *p0h = G1 + 2U * strF;
    __ubuf__ float* p0l = G2, *stC = G2 + strF, *neg2s0 = G2 + 2U * strF;
    __ubuf__ float* c_rc = G3, *c_s = G3 + strF, *c_dl = G3 + 2U * strF;
    float zero = 0.0f, negTwo = -2.0f, epsDenom = 1e-30f;
    float rc2Hi = meta.rc2h, negRc2Lo = -meta.rc2l;
    vector_dup(c_rc, rc2Hi, reps, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(d2l, d2h, p0h, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmaxs(s0, d2h, zero, reps, 1U, 1U, 8U, 8U);
    vsub(c_s, d2h, c_rc, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(d2l, stC, d2l, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsqrt(s0, s0, reps, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadds(c_dl, d2l, negRc2Lo, reps, 1U, 1U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(s0h), reinterpret_cast<__ubuf__ uint16_t*>(s0),
         UbPtr<uint16_t>(ubBase, H_SPLIT_MASK), reps, 1U, 1U, 1U, 8U, 8U, 0U);
    vmaxs(neg2s0, s0, epsDenom, reps, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(c_s, c_s, c_dl, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(neg2s0, neg2s0, negTwo, reps, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_lt(UbPtr<uint8_t>(ubBase, H_MASK0), c_s, zero, reps, 1U, 1U, 8U, 8U);
    DS48RefineSqrtAndSelect(ubBase, d2h, d2l, s0, s0h, s0l, p0h, p0l, stC, neg2s0,
                            G5, G5 + strF, G5 + 2U * strF, outValsByteOff, validMaskOff, reps);
}

static __aicore__ __attribute__((noinline)) void DirectCartesianDS48Cold(
    uint64_t ubBase, BoxMeta* pMeta, uint64_t gBasePack,
    uint64_t eBasePack, uint64_t outMaskPack, uint64_t ctrlPack)
{
    BoxMeta& meta = *pMeta;
    const uint32_t arenaOff = static_cast<uint32_t>(gBasePack & 0xFFFFFFFFULL);
    const uint32_t grpStride = static_cast<uint32_t>(gBasePack >> 32U);
    const uint32_t e0Off = static_cast<uint32_t>(eBasePack & 0xFFFFFFFFULL);
    const uint32_t e1Off = static_cast<uint32_t>(eBasePack >> 32U);
    const uint32_t outValsByteOff = static_cast<uint32_t>(outMaskPack & 0xFFFFFFFFULL);
    const uint32_t validMaskOff = static_cast<uint32_t>(outMaskPack >> 32U);
    const uint8_t reps = static_cast<uint8_t>(ctrlPack & 0xFFULL);
    const bool skipPbcWrap = ((ctrlPack >> 8U) & 1ULL) != 0ULL;
    const uint32_t gMode = static_cast<uint32_t>((ctrlPack >> 9U) & 3ULL);

    __ubuf__ float* grps[6] = {
        UbPtr<float>(ubBase, arenaOff + 0U * grpStride), UbPtr<float>(ubBase, arenaOff + 1U * grpStride),
        UbPtr<float>(ubBase, arenaOff + 2U * grpStride), UbPtr<float>(ubBase, arenaOff + 3U * grpStride),
        UbPtr<float>(ubBase, arenaOff + 4U * grpStride), UbPtr<float>(ubBase, arenaOff + 5U * grpStride)
    };
    __ubuf__ float* G0 = (gMode == 0U) ? grps[0] : ((gMode == 1U) ? grps[3] : grps[2]);
    __ubuf__ float* G1 = (gMode == 0U) ? grps[1] : ((gMode == 1U) ? grps[4] : grps[3]);
    __ubuf__ float* G2 = (gMode == 0U) ? grps[2] : grps[0];
    __ubuf__ float* G3 = (gMode == 0U) ? grps[3] : grps[1];
    __ubuf__ float* G4 = (gMode == 1U) ? grps[2] : grps[4];
    __ubuf__ float* G5 = grps[5];
    __ubuf__ float* E0 = UbPtr<float>(ubBase, e0Off);
    __ubuf__ float* E1 = UbPtr<float>(ubBase, e1Off);
    const uint8_t rep3 = static_cast<uint8_t>(reps * 3U);
    const uint32_t strF = static_cast<uint32_t>(reps) * 64U;

    if (!skipPbcWrap) {
        DS48ApplyPbcWrap(meta, G0, G1, G2, G3, G4, G5, E0, E1, strF, reps, rep3);
    }
    __ubuf__ float* dvL = skipPbcWrap ? G1 : G3;
    __ubuf__ float* vlo = skipPbcWrap ? G3 : G1;
    DS48SquareAndSplit(G0, dvL, G2, vlo, G4, G5, UbPtr<uint16_t>(ubBase, H_SPLIT_MASK), rep3);
    DS48SumSquares(G0, G1, G2, G3, G4, G5, E0, E1, strF, reps);
    DS48CompareAndSqrt(ubBase, meta, G0, G1, G2, G3, G5, outValsByteOff, validMaskOff, strF, reps);
}

} // namespace NsDirectSym
