/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_VEC_POLY_H
#define QIJI_SH_VEC_POLY_H

#include "kunit_sh_dma_util.h"

namespace qiji_sh_ylm {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void ShVecNormK1SameStride(
    __ubuf__ float* pr2, __ubuf__ float* pt0,
    __ubuf__ float* px, __ubuf__ float* py, __ubuf__ float* pz) {
    vmul(pr2, px, px, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pr2, py, py, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pr2, pz, pz, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(pr2, pr2, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pt0, pt0, pr2, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(px, px, pt0, 1, 1, 1, 1, 8, 8, 8);
    vmul(py, py, pt0, 1, 1, 1, 1, 8, 8, 8);
    vmul(pz, pz, pt0, 1, 1, 1, 1, 8, 8, 8);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecNormK1Bcast(
    __ubuf__ float* pWork, __ubuf__ float* pSoa, __ubuf__ float* pK1, uint8_t reps) {
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pr2 = pWork + 0 * W_S;
    __ubuf__ float* pt0 = pWork + 1 * W_S;
    vmul(pr2, px, px, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pr2, py, py, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(pr2, pz, pz, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(pr2, pr2, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(pt0, pK1, pr2, reps, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(px, px, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(py, py, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pz, pz, pt0, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecSquaresAndL2Pre(
    __ubuf__ float* pWork, __ubuf__ float* pSoa, uint8_t reps) {
    float k21 = ShVecCoeff::ck21;
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pt0 = pWork + 1 * W_S;
    __ubuf__ float* pt1 = pWork + 2 * W_S;
    __ubuf__ float* px2 = pWork + 3 * W_S;
    __ubuf__ float* py2 = pWork + 4 * W_S;
    __ubuf__ float* pz2 = pWork + 5 * W_S;
    vmul(px2, px, px, reps, 1, 1, 1, 8, 8, 8);
    vmul(py2, py, py, reps, 1, 1, 1, 8, 8, 8);
    vmul(pz2, pz, pz, reps, 1, 1, 1, 8, 8, 8);
    vmul(pt1, px, py, reps, 1, 1, 1, 8, 8, 8);
    vmuls(pt0, pz, k21, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecPolyL3StageA(
    __ubuf__ float* pWork6, __ubuf__ float* pSoa, uint8_t reps) {
    float k22x2 = ShVecCoeff::ck22x2;
    float k20a = ShVecCoeff::ck20a;
    float k31a = ShVecCoeff::ck31a;
    float k30a = ShVecCoeff::ck30a;
    float k33n3 = ShVecCoeff::ck33n3;
    float k33n = ShVecCoeff::ck33n;
    float k32s = ShVecCoeff::ck32s;
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pr2 = pWork6 + 0 * W_S;
    __ubuf__ float* pt0 = pWork6 + 1 * W_S;
    __ubuf__ float* pt1 = pWork6 + 2 * W_S;
    __ubuf__ float* px2 = pWork6 + 3 * W_S;
    __ubuf__ float* py2 = pWork6 + 4 * W_S;
    __ubuf__ float* pz2 = pWork6 + 5 * W_S;
    vsub(pSoa + 8 * SOA_S, px2, py2, reps, 1, 1, 1, 8, 8, 8);
    vmuls(pSoa + 4 * SOA_S, pt1, k22x2, reps, 1, 1, 8, 8);
    vmuls(pSoa + 6 * SOA_S, pz2, k20a, reps, 1, 1, 8, 8);
    vmul(pSoa + 5 * SOA_S, py, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 7 * SOA_S, px, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmuls(pr2, pz2, k31a, reps, 1, 1, 8, 8);
    vmuls(pSoa + 12 * SOA_S, pz2, k30a, reps, 1, 1, 8, 8);
    vmuls(pSoa + 15 * SOA_S, py2, k33n3, reps, 1, 1, 8, 8);
    vmuls(pSoa + 9 * SOA_S, py2, k33n, reps, 1, 1, 8, 8);
    vmuls(pt0, pz, k32s, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecPolyL3StageB(
    __ubuf__ float* pWork6, __ubuf__ float* pSoa, uint8_t reps) {
    float k22 = ShVecCoeff::ck22;
    float k20b = ShVecCoeff::ck20b;
    float k33 = ShVecCoeff::ck33;
    float k33x3 = ShVecCoeff::ck33x3;
    float k31b = ShVecCoeff::ck31b;
    float k30b = ShVecCoeff::ck30b;
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pr2 = pWork6 + 0 * W_S;
    __ubuf__ float* pt0 = pWork6 + 1 * W_S;
    __ubuf__ float* px2 = pWork6 + 3 * W_S;
    vmuls(pSoa + 8 * SOA_S, pSoa + 8 * SOA_S, k22, reps, 1, 1, 8, 8);
    vadds(pSoa + 6 * SOA_S, pSoa + 6 * SOA_S, k20b, reps, 1, 1, 8, 8);
    vaxpy(pSoa + 15 * SOA_S, px2, k33, reps, 1, 1, 8, 8);
    vaxpy(pSoa + 9 * SOA_S, px2, k33x3, reps, 1, 1, 8, 8);
    vadds(pr2, pr2, k31b, reps, 1, 1, 8, 8);
    vadds(pSoa + 12 * SOA_S, pSoa + 12 * SOA_S, k30b, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pSoa + 15 * SOA_S, px, pSoa + 15 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 9 * SOA_S, py, pSoa + 9 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 10 * SOA_S, pSoa + 4 * SOA_S, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 14 * SOA_S, pSoa + 8 * SOA_S, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 11 * SOA_S, py, pr2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 13 * SOA_S, px, pr2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 12 * SOA_S, pz, pSoa + 12 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecComputeL3K1(
    __ubuf__ float* pWork6, __ubuf__ float* pSoa, __ubuf__ float* pK1, uint8_t reps) {
    ShVecNormK1Bcast<SOA_S, W_S>(pWork6, pSoa, pK1, reps);
    ShVecSquaresAndL2Pre<SOA_S, W_S>(pWork6, pSoa, reps);
    ShVecPolyL3StageA<SOA_S, W_S>(pWork6, pSoa, reps);
    ShVecPolyL3StageB<SOA_S, W_S>(pWork6, pSoa, reps);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecPolyL4StageA(
    __ubuf__ float* pWork8, __ubuf__ float* pSoa, uint8_t reps) {
    float k20a = ShVecCoeff::ck20a;
    float k31a = ShVecCoeff::ck31a;
    float k30a = ShVecCoeff::ck30a;
    float k33n3 = ShVecCoeff::ck33n3;
    float k33n = ShVecCoeff::ck33n;
    float k42a = ShVecCoeff::ck42a;
    float k41a = ShVecCoeff::ck41a;
    float k40a = ShVecCoeff::ck40a;
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pr2 = pWork8 + 0 * W_S;
    __ubuf__ float* pt0 = pWork8 + 1 * W_S;
    __ubuf__ float* pt1 = pWork8 + 2 * W_S;
    __ubuf__ float* px2 = pWork8 + 3 * W_S;
    __ubuf__ float* py2 = pWork8 + 4 * W_S;
    __ubuf__ float* pz2 = pWork8 + 5 * W_S;
    __ubuf__ float* pt42 = pWork8 + 6 * W_S;
    __ubuf__ float* pt41 = pWork8 + 7 * W_S;
    vsub(pSoa + 22 * SOA_S, px2, py2, reps, 1, 1, 1, 8, 8, 8);
    vadd(pSoa + 18 * SOA_S, pt1, pt1, reps, 1, 1, 1, 8, 8, 8);
    vmuls(pSoa + 6 * SOA_S, pz2, k20a, reps, 1, 1, 8, 8);
    vmul(pSoa + 5 * SOA_S, py, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 7 * SOA_S, px, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmuls(pr2, pz2, k31a, reps, 1, 1, 8, 8);
    vmuls(pSoa + 12 * SOA_S, pz2, k30a, reps, 1, 1, 8, 8);
    vmuls(pSoa + 15 * SOA_S, py2, k33n3, reps, 1, 1, 8, 8);
    vmuls(pSoa + 9 * SOA_S, py2, k33n, reps, 1, 1, 8, 8);
    vmuls(pt42, pz2, k42a, reps, 1, 1, 8, 8);
    vmuls(pt41, pz2, k41a, reps, 1, 1, 8, 8);
    vmuls(pSoa + 20 * SOA_S, pz2, k40a, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecPolyL4StageB(
    __ubuf__ float* pWork8, __ubuf__ float* pSoa, uint8_t reps) {
    float k22 = ShVecCoeff::ck22;
    float k20b = ShVecCoeff::ck20b;
    float k33 = ShVecCoeff::ck33;
    float k33x3 = ShVecCoeff::ck33x3;
    float k31b = ShVecCoeff::ck31b;
    float k30b = ShVecCoeff::ck30b;
    float k32s = ShVecCoeff::ck32s;
    float k43s = ShVecCoeff::ck43s;
    float k42b = ShVecCoeff::ck42b;
    float k41b = ShVecCoeff::ck41b;
    float k40b = ShVecCoeff::ck40b;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pr2 = pWork8 + 0 * W_S;
    __ubuf__ float* pt0 = pWork8 + 1 * W_S;
    __ubuf__ float* pt1 = pWork8 + 2 * W_S;
    __ubuf__ float* px2 = pWork8 + 3 * W_S;
    __ubuf__ float* pt42 = pWork8 + 6 * W_S;
    __ubuf__ float* pt41 = pWork8 + 7 * W_S;
    vmuls(pSoa + 4 * SOA_S, pSoa + 18 * SOA_S, k22, reps, 1, 1, 8, 8);
    vmuls(pSoa + 8 * SOA_S, pSoa + 22 * SOA_S, k22, reps, 1, 1, 8, 8);
    vadds(pSoa + 6 * SOA_S, pSoa + 6 * SOA_S, k20b, reps, 1, 1, 8, 8);
    vaxpy(pSoa + 15 * SOA_S, px2, k33, reps, 1, 1, 8, 8);
    vaxpy(pSoa + 9 * SOA_S, px2, k33x3, reps, 1, 1, 8, 8);
    vadds(pr2, pr2, k31b, reps, 1, 1, 8, 8);
    vadds(pSoa + 12 * SOA_S, pSoa + 12 * SOA_S, k30b, reps, 1, 1, 8, 8);
    vmuls(pt0, pz, k32s, reps, 1, 1, 8, 8);
    vmuls(pt1, pz, k43s, reps, 1, 1, 8, 8);
    vadds(pt42, pt42, k42b, reps, 1, 1, 8, 8);
    vadds(pt41, pt41, k41b, reps, 1, 1, 8, 8);
    vadds(pSoa + 20 * SOA_S, pSoa + 20 * SOA_S, k40b, reps, 1, 1, 8, 8);
    vsub(pSoa + 24 * SOA_S, pSoa + 22 * SOA_S, pSoa + 18 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vadd(pSoa + 16 * SOA_S, pSoa + 22 * SOA_S, pSoa + 18 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 17 * SOA_S, pSoa + 22 * SOA_S, pSoa + 18 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecPolyL4StageC(
    __ubuf__ float* pWork8, __ubuf__ float* pSoa, uint8_t reps) {
    float k44s = ShVecCoeff::ck44s;
    float k40c = ShVecCoeff::ck40c;
    float k44 = ShVecCoeff::ck44;
    __ubuf__ float* px = pSoa + 3 * SOA_S;
    __ubuf__ float* py = pSoa + 1 * SOA_S;
    __ubuf__ float* pz = pSoa + 2 * SOA_S;
    __ubuf__ float* pr2 = pWork8 + 0 * W_S;
    __ubuf__ float* pt0 = pWork8 + 1 * W_S;
    __ubuf__ float* pt1 = pWork8 + 2 * W_S;
    __ubuf__ float* px2 = pWork8 + 3 * W_S;
    __ubuf__ float* py2 = pWork8 + 4 * W_S;
    __ubuf__ float* pz2 = pWork8 + 5 * W_S;
    __ubuf__ float* pt42 = pWork8 + 6 * W_S;
    __ubuf__ float* pt41 = pWork8 + 7 * W_S;
    vmul(pSoa + 15 * SOA_S, px, pSoa + 15 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 9 * SOA_S, py, pSoa + 9 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 10 * SOA_S, pSoa + 4 * SOA_S, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 14 * SOA_S, pSoa + 8 * SOA_S, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 11 * SOA_S, py, pr2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 13 * SOA_S, px, pr2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 12 * SOA_S, pz, pSoa + 12 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmul(px2, pSoa + 24 * SOA_S, pSoa + 16 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    vmuls(pSoa + 16 * SOA_S, pSoa + 17 * SOA_S, k44s, reps, 1, 1, 8, 8);
    vmul(pSoa + 18 * SOA_S, pSoa + 4 * SOA_S, pt42, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 22 * SOA_S, pSoa + 8 * SOA_S, pt42, reps, 1, 1, 1, 8, 8, 8);
    vmul(py2, pz, pt41, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 20 * SOA_S, pz2, pSoa + 20 * SOA_S, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(pSoa + 17 * SOA_S, pSoa + 9 * SOA_S, pt1, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 23 * SOA_S, pSoa + 15 * SOA_S, pt1, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 19 * SOA_S, py, py2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSoa + 21 * SOA_S, px, py2, reps, 1, 1, 1, 8, 8, 8);
    vadds(pSoa + 20 * SOA_S, pSoa + 20 * SOA_S, k40c, reps, 1, 1, 8, 8);
    vmuls(pSoa + 24 * SOA_S, px2, k44, reps, 1, 1, 8, 8);
}

template <int SOA_S, int W_S>
__aicore__ inline void ShVecComputeL4K1(
    __ubuf__ float* pWork8, __ubuf__ float* pSoa, __ubuf__ float* pK1, uint8_t reps) {
    ShVecNormK1Bcast<SOA_S, W_S>(pWork8, pSoa, pK1, reps);
    ShVecSquaresAndL2Pre<SOA_S, W_S>(pWork8, pSoa, reps);
    ShVecPolyL4StageA<SOA_S, W_S>(pWork8, pSoa, reps);
    ShVecPolyL4StageB<SOA_S, W_S>(pWork8, pSoa, reps);
    ShVecPolyL4StageC<SOA_S, W_S>(pWork8, pSoa, reps);
}

#endif

}

#endif
