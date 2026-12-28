/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_VEC_MAT_H
#define KUNIT_ME_VEC_MAT_H

#include "kunit_me_vec_prim.h"

namespace me_mp_dev {

#ifdef __DAV_C220_VEC__

struct MeFastMat {
    __aicore__ __attribute__((always_inline)) static void BuildTrOff64(
        __ubuf__ uint32_t* offU32, __ubuf__ float* tmpF)
    {
        MeDma::MaskAll();
        float s4 = 4.0f;
        float s8 = 8.0f;
        float s16 = 16.0f;
        float s32 = 32.0f;
        float s64 = 64.0f;
        float s128 = 128.0f;
        vadds(tmpF + 64, tmpF, s4, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 128, tmpF, s8, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 256, tmpF, s16, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 512, tmpF, s32, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 1024, tmpF, s64, 16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 2048, tmpF, s128, 32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(offU32), tmpF, 64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) static void BuildTrOff32(
        __ubuf__ uint32_t* offU32, __ubuf__ float* tmpF)
    {
        float s4 = 4.0f;
        float s8 = 8.0f;
        float s16 = 16.0f;
        float s32 = 32.0f;
        float s64 = 64.0f;
        MeDma::MaskLow(32);
        vadds(tmpF + 32, tmpF, s4, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MeDma::MaskAll();
        vadds(tmpF + 64, tmpF, s8, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 128, tmpF, s16, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 256, tmpF, s32, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 512, tmpF, s64, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(offU32), tmpF, 16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) static void BuildTrOff16(
        __ubuf__ uint32_t* offU32, __ubuf__ float* tmpF)
    {
        float s4 = 4.0f;
        float s8 = 8.0f;
        float s16 = 16.0f;
        float s32 = 32.0f;
        MeDma::MaskLow(16);
        vadds(tmpF + 16, tmpF, s4, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MeDma::MaskLow(32);
        vadds(tmpF + 32, tmpF, s8, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MeDma::MaskAll();
        vadds(tmpF + 64, tmpF, s16, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(tmpF + 128, tmpF, s32, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(offU32), tmpF, 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) static void BuildTrOff8(
        __ubuf__ uint32_t* offU32, __ubuf__ float* tmpF)
    {
        float s4 = 4.0f;
        float s8 = 8.0f;
        float s16 = 16.0f;
        MeDma::MaskLow(8);
        vadds(tmpF + 8, tmpF, s4, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MeDma::MaskLow(16);
        vadds(tmpF + 16, tmpF, s8, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MeDma::MaskLow(32);
        vadds(tmpF + 32, tmpF, s16, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MeDma::MaskAll();
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(offU32), tmpF, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ __attribute__((always_inline)) static void BuildTrOffsets(
        __ubuf__ uint32_t* offU32, __ubuf__ float* tmpF, int32_t dim)
    {
        for (int32_t k = 0; k < dim; ++k) {
            tmpF[k] = static_cast<float>(k * dim * 4);
        }
        MePipeSync::SToV();
        if (dim == 64) {
            BuildTrOff64(offU32, tmpF);
        } else if (dim == 32) {
            BuildTrOff32(offU32, tmpF);
        } else if (dim == 16) {
            BuildTrOff16(offU32, tmpF);
        } else {
            BuildTrOff8(offU32, tmpF);
        }
    }

    __aicore__ __attribute__((always_inline)) static void TransposeSquare(
        __ubuf__ float* dstT, __ubuf__ float* srcW, __ubuf__ uint32_t* offU32, int32_t dim)
    {
        MeDma::MaskAll();
        uint8_t rep = static_cast<uint8_t>((dim * dim) >> 6);
        uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(srcW));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(dstT), offU32, base, 8, rep);
    }

    __aicore__ __attribute__((always_inline)) static void MatMul64(
        __ubuf__ float* out, __ubuf__ float* x1, __ubuf__ float* w1T,
        __ubuf__ float* x2, __ubuf__ float* w2T, __ubuf__ float* prod,
        __ubuf__ float* tmp, int32_t rows, bool dual)
    {
        MeDma::MaskAll();
        for (int32_t r0 = 0; r0 < rows; r0 += 3) {
            int32_t cur = (r0 + 3 <= rows) ? 3 : (rows - r0);
            for (int32_t b = 0; b < cur; ++b) {
                vmul(prod + b * 4096, w1T, x1 + (r0 + b) * 64, 64, 1, 1, 1, 8, 8, 0);
            }
            if (dual) {
                pipe_barrier(PIPE_V);
                for (int32_t b = 0; b < cur; ++b) {
                    vmla(prod + b * 4096, w2T, x2 + (r0 + b) * 64, 64, 1, 1, 1, 8, 8, 0);
                }
            }
            pipe_barrier(PIPE_V);
            vcgadd(tmp, prod, static_cast<uint8_t>(cur * 64), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcgadd(out + r0 * 64, tmp, static_cast<uint8_t>(cur * 8), 1, 1, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ __attribute__((always_inline)) static void MatMul32(
        __ubuf__ float* out, __ubuf__ float* x1, __ubuf__ float* w1T,
        __ubuf__ float* x2, __ubuf__ float* w2T, __ubuf__ float* dup0,
        __ubuf__ float* dup1, __ubuf__ float* prod, int32_t rows, bool dual)
    {
        float zeroVal = 0.0f;
        for (int32_t r0 = 0; r0 < rows; r0 += 15) {
            int32_t cur = (r0 + 15 <= rows) ? 15 : (rows - r0);
            MeDma::MaskLow(32);
            vadds(dup0, x1 + r0 * 32, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 4);
            vadds(dup0 + 32, x1 + r0 * 32, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 4);
            if (dual) {
                vadds(dup1, x2 + r0 * 32, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 4);
                vadds(dup1 + 32, x2 + r0 * 32, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            MeDma::MaskAll();
            for (int32_t b = 0; b < cur; ++b) {
                vmul(prod + b * 1024, w1T, dup0 + b * 64, 16, 1, 1, 1, 8, 8, 0);
            }
            if (dual) {
                pipe_barrier(PIPE_V);
                for (int32_t b = 0; b < cur; ++b) {
                    vmla(prod + b * 1024, w2T, dup1 + b * 64, 16, 1, 1, 1, 8, 8, 0);
                }
            }
            pipe_barrier(PIPE_V);
            vcgadd(dup0, prod, static_cast<uint8_t>(cur * 16), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcpadd(prod, dup0, static_cast<uint8_t>(cur * 2), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcpadd(out + r0 * 32, prod, static_cast<uint8_t>(cur), 1, 1, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ __attribute__((always_inline)) static void MatMul16(
        __ubuf__ float* out, __ubuf__ float* x1, __ubuf__ float* w1T,
        __ubuf__ float* x2, __ubuf__ float* w2T, __ubuf__ float* dup0,
        __ubuf__ float* dup1, __ubuf__ float* prod, int32_t rows, bool dual)
    {
        float zeroVal = 0.0f;
        for (int32_t r0 = 0; r0 < rows; r0 += 32) {
            int32_t cur = (r0 + 32 <= rows) ? 32 : (rows - r0);
            MeDma::MaskLow(16);
            for (int32_t q = 0; q < 4; ++q) {
                vadds(dup0 + q * 16, x1 + r0 * 16, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 2);
            }
            if (dual) {
                for (int32_t q = 0; q < 4; ++q) {
                    vadds(dup1 + q * 16, x2 + r0 * 16, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 2);
                }
            }
            pipe_barrier(PIPE_V);
            MeDma::MaskAll();
            for (int32_t b = 0; b < cur; ++b) {
                vmul(prod + b * 256, w1T, dup0 + b * 64, 4, 1, 1, 1, 8, 8, 0);
            }
            if (dual) {
                pipe_barrier(PIPE_V);
                for (int32_t b = 0; b < cur; ++b) {
                    vmla(prod + b * 256, w2T, dup1 + b * 64, 4, 1, 1, 1, 8, 8, 0);
                }
            }
            pipe_barrier(PIPE_V);
            vcgadd(dup0, prod, static_cast<uint8_t>(cur * 4), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcpadd(out + r0 * 16, dup0, static_cast<uint8_t>((cur + 1) >> 1), 1, 1, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ __attribute__((always_inline)) static void MatMul8(
        __ubuf__ float* out, __ubuf__ float* x1, __ubuf__ float* w1T,
        __ubuf__ float* x2, __ubuf__ float* w2T, __ubuf__ float* dup0,
        __ubuf__ float* dup1, __ubuf__ float* prod, int32_t rows, bool dual)
    {
        float zeroVal = 0.0f;
        for (int32_t r0 = 0; r0 < rows; r0 += 32) {
            int32_t cur = (r0 + 32 <= rows) ? 32 : (rows - r0);
            MeDma::MaskLow(8);
            for (int32_t c = 0; c < 8; ++c) {
                vadds(dup0 + c * 8, x1 + r0 * 8, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 1);
            }
            if (dual) {
                for (int32_t c = 0; c < 8; ++c) {
                    vadds(dup1 + c * 8, x2 + r0 * 8, zeroVal, static_cast<uint8_t>(cur), 1, 1, 8, 1);
                }
            }
            pipe_barrier(PIPE_V);
            MeDma::MaskAll();
            vmul(prod, dup0, w1T, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 0);
            if (dual) {
                pipe_barrier(PIPE_V);
                vmla(prod, dup1, w2T, static_cast<uint8_t>(cur), 1, 1, 1, 8, 8, 0);
            }
            pipe_barrier(PIPE_V);
            vcgadd(out + r0 * 8, prod, static_cast<uint8_t>(cur), 1, 1, 8);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ __attribute__((always_inline)) static void MatMulSq(
        int32_t dim, __ubuf__ float* out, __ubuf__ float* x1, __ubuf__ float* w1T,
        __ubuf__ float* x2, __ubuf__ float* w2T, __ubuf__ float* dup0,
        __ubuf__ float* dup1, __ubuf__ float* prod, int32_t rows, bool dual)
    {
        if (dim == 32) {
            MatMul32(out, x1, w1T, x2, w2T, dup0, dup1, prod, rows, dual);
        } else if (dim == 16) {
            MatMul16(out, x1, w1T, x2, w2T, dup0, dup1, prod, rows, dual);
        } else {
            MatMul8(out, x1, w1T, x2, w2T, dup0, dup1, prod, rows, dual);
        }
    }
};

#endif

}

#endif
