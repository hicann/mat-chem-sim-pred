/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_R8_VEC64_H
#define QIJI_KUNIT_CG_R8_VEC64_H

#include "kunit_cg_general.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void R8ContractK9(
    __ubuf__ float* uaSoa, __ubuf__ float* ubSoa, __ubuf__ float* uWb,
    __ubuf__ float* ut0, __ubuf__ float* ut1, __ubuf__ float* ut2, uint8_t rpt) {
    vmul(ut0, ubSoa + 0, uWb + 0 * 8, rpt, 1, 0, 9, 8, 0, 72);
    vmul(ut1, ubSoa + 0, uWb + 3 * 8, rpt, 1, 0, 9, 8, 0, 72);
    vmul(ut2, ubSoa + 0, uWb + 6 * 8, rpt, 1, 0, 9, 8, 0, 72);
    pipe_barrier(PIPE_V);
    vmla(ut0, ubSoa + 24, uWb + 1 * 8, rpt, 1, 0, 9, 8, 0, 72);
    vmla(ut1, ubSoa + 24, uWb + 4 * 8, rpt, 1, 0, 9, 8, 0, 72);
    vmla(ut2, ubSoa + 24, uWb + 7 * 8, rpt, 1, 0, 9, 8, 0, 72);
    pipe_barrier(PIPE_V);
    vmla(ut0, ubSoa + 48, uWb + 2 * 8, rpt, 1, 0, 9, 8, 0, 72);
    vmla(ut1, ubSoa + 48, uWb + 5 * 8, rpt, 1, 0, 9, 8, 0, 72);
    vmla(ut2, ubSoa + 48, uWb + 8 * 8, rpt, 1, 0, 9, 8, 0, 72);
    pipe_barrier(PIPE_V);
    vmul(ut0, ut0, uaSoa + 0, rpt, 1, 1, 0, 8, 8, 0);
    vmul(ut1, ut1, uaSoa + 24, rpt, 1, 1, 0, 8, 8, 0);
    vmul(ut2, ut2, uaSoa + 48, rpt, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut1, rpt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut2, rpt, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void R8ContractK3(
    __ubuf__ float* vecSoa, __ubuf__ float* scalRaw, __ubuf__ float* uWb,
    __ubuf__ float* ut0, __ubuf__ float* ut1, __ubuf__ float* ut2, uint8_t rpt) {
    vmul(ut0, vecSoa + 0, uWb + 0 * 8, rpt, 1, 0, 3, 8, 0, 24);
    vmul(ut1, vecSoa + 24, uWb + 1 * 8, rpt, 1, 0, 3, 8, 0, 24);
    vmul(ut2, vecSoa + 48, uWb + 2 * 8, rpt, 1, 0, 3, 8, 0, 24);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut1, rpt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut2, rpt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(ut0, ut0, scalRaw, rpt, 1, 1, 0, 8, 8, 0);
}

__aicore__ inline bool R8AccumPaths(
    const CgKernelArgs& args, const __ubuf__ uint64_t* up64,
    __ubuf__ float* ut0, __ubuf__ float* uoBlk) {
    if (args.pCnt == 1) {
        int32_t wo = 0;
        uint32_t oab = 0u;
        int32_t oo = 0;
        DecodePathEntry(up64, 0, wo, oab, oo);
        return (oab == 0u && oo == 0 && wo == args.width);
    }
    pipe_barrier(PIPE_V);
    SetNormMask(0ULL, 0xFFULL);
    const bool ok = AccumPathsStrided(args, up64, ut0, uoBlk, 8, 1);
    SetNormMask(-1ULL, -1ULL);
    return ok;
}

__aicore__ inline void R8PrepareAndDeinterleave(
    const CgKernelArgs& args, int32_t r0, int32_t rows, int32_t totWF, int32_t aosW) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(256ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ float* uWRaw = reinterpret_cast<__ubuf__ float*>(768ULL);
    __ubuf__ uint64_t* umP3 = reinterpret_cast<__ubuf__ uint64_t*>(1792ULL);
    __ubuf__ uint32_t* umOut = reinterpret_cast<__ubuf__ uint32_t*>(2048ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(2304ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(2688ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(3072ULL);
    __ubuf__ float* ut0 = reinterpret_cast<__ubuf__ float*>(11264ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(13312ULL);
    __ubuf__ float* uoBlk = reinterpret_cast<__ubuf__ float*>(14336ULL);
    __ubuf__ float* uoAos = reinterpret_cast<__ubuf__ float*>(15360ULL);

    LoadPathAbWBlocks(args, up, uaRaw, ubRaw, uWRaw, r0, rows, totWF);
    SetNormMask(-1ULL, -1ULL);
    float zeroVal = 0.0f;
    if (args.pCnt > 1) {
        vector_dup(uoBlk, zeroVal, static_cast<uint8_t>((args.width + 7) >> 3), 1, 1, 8, 0);
    }
    if (args.w1 == 3 || args.w2 == 3) {
        InitPerm3Mask(umP3, false);
    }
    InitOutPackMask(umOut, args.width, aosW);
    SetupTransposeVa((args.pCnt == 1) ? ut0 : uoBlk, 8, uoAos, ut2, aosW);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    if (args.w1 == 3) {
        Deinterleave3Comp(uaSoa, uaRaw, umP3, 24, 1);
    }
    if (args.w2 == 3) {
        Deinterleave3Comp(ubSoa, ubRaw, umP3, 24, 1);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uWb), reinterpret_cast<__ubuf__ uint32_t*>(uWRaw),
          1, 8, static_cast<uint8_t>((totWF + 7) >> 3));
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunCgR8(const CgKernelArgs& args) {
    const int32_t bn = static_cast<int32_t>(args.bn);
    const int32_t r0 = static_cast<int32_t>(AscendC::GetBlockIdx()) * 8;
    if (r0 >= bn) {
        return;
    }
    const int32_t rows = ((bn - r0) > 8) ? 8 : (bn - r0);
    const int32_t kDim = args.w1 * args.w2;
    const int32_t totR = (args.pCnt == 1) ? args.width : (args.pCnt * args.loRows);
    const uint8_t rpt = static_cast<uint8_t>((totR + 7) >> 3);
    const int32_t aosW = (args.width <= 8) ? 8 : 16;
    R8PrepareAndDeinterleave(args, r0, rows, totR * kDim, aosW);

    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(256ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ uint32_t* umOut = reinterpret_cast<__ubuf__ uint32_t*>(2048ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(2304ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(2688ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(3072ULL);
    __ubuf__ float* ut0 = reinterpret_cast<__ubuf__ float*>(11264ULL);
    __ubuf__ float* ut1 = reinterpret_cast<__ubuf__ float*>(12288ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(13312ULL);
    __ubuf__ float* uoBlk = reinterpret_cast<__ubuf__ float*>(14336ULL);
    __ubuf__ float* uoAos = reinterpret_cast<__ubuf__ float*>(15360ULL);
    __ubuf__ float* uoPack = reinterpret_cast<__ubuf__ float*>(16384ULL);

    if (kDim == 9) {
        R8ContractK9(uaSoa, ubSoa, uWb, ut0, ut1, ut2, rpt);
    } else if (args.w1 == 1 && args.w2 == 3) {
        R8ContractK3(ubSoa, uaRaw, uWb, ut0, ut1, ut2, rpt);
    } else {
        R8ContractK3(uaSoa, ubRaw, uWb, ut0, ut1, ut2, rpt);
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (!R8AccumPaths(args, reinterpret_cast<const __ubuf__ uint64_t*>(up), ut0, uoBlk)) {
        pipe_barrier(PIPE_ALL);
        RunGeneralRows(args, r0, r0 + rows);
        return;
    }
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA4, VA6, 1, 0, 0);
    PackAndStoreOutput(args.out + r0 * args.width, uoAos, uoPack, umOut, rows, args.width, aosW);
}

__aicore__ inline void Vec64Contract3x3(
    __ubuf__ float* uaSoa, __ubuf__ float* ubSoa, __ubuf__ float* uWb,
    __ubuf__ float* ut0, __ubuf__ float* ut1, __ubuf__ float* ut2, uint8_t tr) {
    vmul(ut0, ubSoa + 0, uWb + 0 * 8, tr, 1, 1, 0, 8, 0, 9);
    vmul(ut1, ubSoa + 0, uWb + 3 * 8, tr, 1, 1, 0, 8, 0, 9);
    vmul(ut2, ubSoa + 0, uWb + 6 * 8, tr, 1, 1, 0, 8, 0, 9);
    pipe_barrier(PIPE_V);
    vmla(ut0, ubSoa + 64, uWb + 1 * 8, tr, 1, 1, 0, 8, 0, 9);
    vmla(ut1, ubSoa + 64, uWb + 4 * 8, tr, 1, 1, 0, 8, 0, 9);
    vmla(ut2, ubSoa + 64, uWb + 7 * 8, tr, 1, 1, 0, 8, 0, 9);
    pipe_barrier(PIPE_V);
    vmla(ut0, ubSoa + 128, uWb + 2 * 8, tr, 1, 1, 0, 8, 0, 9);
    vmla(ut1, ubSoa + 128, uWb + 5 * 8, tr, 1, 1, 0, 8, 0, 9);
    vmla(ut2, ubSoa + 128, uWb + 8 * 8, tr, 1, 1, 0, 8, 0, 9);
    pipe_barrier(PIPE_V);
    vmul(ut0, ut0, uaSoa + 0, tr, 1, 1, 1, 8, 8, 0);
    vmul(ut1, ut1, uaSoa + 64, tr, 1, 1, 1, 8, 8, 0);
    vmul(ut2, ut2, uaSoa + 128, tr, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut1, tr, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut2, tr, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void Vec64PrepareAndDeinterleave(
    const CgKernelArgs& args, int32_t r0, int32_t rows, int32_t totWF, int32_t aosW) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(256ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(1280ULL);
    __ubuf__ float* uWRaw = reinterpret_cast<__ubuf__ float*>(2304ULL);
    __ubuf__ uint64_t* umP3 = reinterpret_cast<__ubuf__ uint64_t*>(3328ULL);
    __ubuf__ uint32_t* umOut = reinterpret_cast<__ubuf__ uint32_t*>(3584ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(3840ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(4608ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(5376ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(26624ULL);
    __ubuf__ float* uoSum = reinterpret_cast<__ubuf__ float*>(32768ULL);
    __ubuf__ float* uoAos = reinterpret_cast<__ubuf__ float*>(36864ULL);

    LoadPathAbWBlocks(args, up, uaRaw, ubRaw, uWRaw, r0, rows, totWF);
    SetNormMask(-1ULL, -1ULL);
    float zeroVal = 0.0f;
    vector_dup(uoSum, zeroVal, static_cast<uint8_t>(args.width), 1, 1, 8, 0);
    InitPerm3Mask(umP3, true);
    InitOutPackMask(umOut, args.width, aosW);
    SetupTransposeVa(uoSum, 64, uoAos, ut2, aosW);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint16_t repA = static_cast<uint16_t>((rows * 3 + 63) >> 6);
    Deinterleave3Comp(uaSoa, uaRaw, umP3, 64, repA);
    Deinterleave3Comp(ubSoa, ubRaw, umP3, 64, repA);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uWb), reinterpret_cast<__ubuf__ uint32_t*>(uWRaw),
          1, 8, static_cast<uint8_t>((totWF + 7) >> 3));
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunCgVec64(const CgKernelArgs& args) {
    const int32_t bn = static_cast<int32_t>(args.bn);
    const int32_t step = (((bn + 1) >> 1) + 7) & ~7;
    const int32_t r0 = static_cast<int32_t>(AscendC::GetBlockIdx()) * step;
    if (r0 >= bn) {
        return;
    }
    const int32_t rows = ((bn - r0) > step) ? step : (bn - r0);
    const uint8_t cBlk = static_cast<uint8_t>((rows + 7) >> 3);
    const int32_t totR = args.pCnt * args.loRows;
    const int32_t aosW = (args.width <= 8) ? 8 : 16;
    Vec64PrepareAndDeinterleave(args, r0, rows, totR * 9, aosW);

    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ uint32_t* umOut = reinterpret_cast<__ubuf__ uint32_t*>(3584ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(3840ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(4608ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(5376ULL);
    __ubuf__ float* ut0 = reinterpret_cast<__ubuf__ float*>(14336ULL);
    __ubuf__ float* ut1 = reinterpret_cast<__ubuf__ float*>(20480ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(26624ULL);
    __ubuf__ float* uoSum = reinterpret_cast<__ubuf__ float*>(32768ULL);
    __ubuf__ float* uoAos = reinterpret_cast<__ubuf__ float*>(36864ULL);
    __ubuf__ float* uoPack = reinterpret_cast<__ubuf__ float*>(40960ULL);

    Vec64Contract3x3(uaSoa, ubSoa, uWb, ut0, ut1, ut2, static_cast<uint8_t>(totR));
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    pipe_barrier(PIPE_V);
    if (!AccumPathsStrided(args, reinterpret_cast<const __ubuf__ uint64_t*>(up), ut0, uoSum, 64, 8)) {
        pipe_barrier(PIPE_ALL);
        RunGeneralRows(args, r0, r0 + rows);
        return;
    }
    pipe_barrier(PIPE_V);
    const uint16_t dstSt = (cBlk > 1) ? static_cast<uint16_t>(aosW) : 0u;
    const uint16_t srcSt = (cBlk > 1) ? 1u : 0u;
    scatter_vnchwconv_b32(VA4, VA6, cBlk, dstSt, srcSt);
    PackAndStoreOutput(args.out + r0 * args.width, uoAos, uoPack, umOut, rows, args.width, aosW);
}

#endif

}

#endif
