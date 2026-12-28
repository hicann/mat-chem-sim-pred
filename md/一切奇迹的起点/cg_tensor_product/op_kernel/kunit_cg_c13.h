/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C13_H
#define QIJI_KUNIT_CG_C13_H

#include "kunit_cg_general.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void C13PrepareAndOuter(
    const CgKernelArgs& args, int32_t r0, int32_t rows, int32_t totWF, int32_t aosW, uint8_t clrR) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float* uWRaw = reinterpret_cast<__ubuf__ float*>(2560ULL);
    __ubuf__ uint64_t* umP3 = reinterpret_cast<__ubuf__ uint64_t*>(6656ULL);
    __ubuf__ uint32_t* umOut = reinterpret_cast<__ubuf__ uint32_t*>(6912ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(7168ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(7936ULL);
    __ubuf__ float* uab = reinterpret_cast<__ubuf__ float*>(8704ULL);
    __ubuf__ float* uWbRaw = reinterpret_cast<__ubuf__ float*>(11264ULL);
    __ubuf__ float* uM0 = reinterpret_cast<__ubuf__ float*>(32768ULL);
    __ubuf__ float* uM1 = reinterpret_cast<__ubuf__ float*>(37888ULL);
    __ubuf__ float* uM2 = reinterpret_cast<__ubuf__ float*>(43008ULL);
    __ubuf__ float* uM3 = reinterpret_cast<__ubuf__ float*>(48128ULL);
    __ubuf__ float* ut0 = reinterpret_cast<__ubuf__ float*>(53248ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(61440ULL);
    __ubuf__ float* uoAos = reinterpret_cast<__ubuf__ float*>(65536ULL);

    LoadPathAbWBlocks(args, up, uaRaw, ubRaw, uWRaw, r0, rows, totWF);
    SetNormMask(-1ULL, -1ULL);
    float zeroVal = 0.0f;
    vector_dup(uM0, zeroVal, clrR, 1, 1, 8, 0);
    vector_dup(uM1, zeroVal, clrR, 1, 1, 8, 0);
    vector_dup(uM2, zeroVal, clrR, 1, 1, 8, 0);
    vector_dup(uM3, zeroVal, clrR, 1, 1, 8, 0);
    InitPerm3Mask(umP3, true);
    InitOutPackMask(umOut, args.width, aosW);
    SetupTransposeVa(ut0, 64, uoAos, ut2, aosW);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint16_t repA = static_cast<uint16_t>((rows * 3 + 63) >> 6);
    Deinterleave3Comp(uaSoa, uaRaw, umP3, 64, repA);
    Deinterleave3Comp(ubSoa, ubRaw, umP3, 64, repA);
    pipe_barrier(PIPE_V);
    vmul(uab + 0 * 64, uaSoa + 0, ubSoa, 3, 1, 1, 1, 8, 0, 8);
    vmul(uab + 3 * 64, uaSoa + 64, ubSoa, 3, 1, 1, 1, 8, 0, 8);
    vmul(uab + 6 * 64, uaSoa + 128, ubSoa, 3, 1, 1, 1, 8, 0, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uWbRaw), reinterpret_cast<__ubuf__ uint32_t*>(uWRaw),
          1, 8, static_cast<uint8_t>((totWF + 7) >> 3));
    pipe_barrier(PIPE_V);
}

__aicore__ inline __ubuf__ float* C13PickBank(
    uint32_t pm, uint32_t* dirty, __ubuf__ float* banks[4]) {
    for (int32_t k = 0; k < 4; ++k) {
        if ((dirty[k] & pm) == 0u) {
            dirty[k] |= pm;
            return banks[k];
        }
    }
    pipe_barrier(PIPE_V);
    dirty[0] = pm;
    dirty[1] = 0u;
    dirty[2] = 0u;
    dirty[3] = 0u;
    return banks[0];
}

__aicore__ inline bool C13MergeWeights4Bank(
    const CgKernelArgs& args, const __ubuf__ uint64_t* up64,
    __ubuf__ float* uWbRaw, __ubuf__ float* uM0, __ubuf__ float* uM1,
    __ubuf__ float* uM2, __ubuf__ float* uM3, uint8_t clrR) {
    const int32_t wsP = args.loRows * 9;
    __ubuf__ float* banks[4] = {uM0, uM1, uM2, uM3};
    uint32_t dirty[4] = {0u, 0u, 0u, 0u};
    set_mask_count();
    for (int32_t p = 0; p < args.pCnt; ++p) {
        int32_t wo = 0;
        uint32_t oab = 0u;
        int32_t oo = 0;
        DecodePathEntry(up64, p, wo, oab, oo);
        if (CheckPathOutOfRange(oab, oo, wo, args.width, args.loRows)) {
            SetNormMask(-1ULL, -1ULL);
            return false;
        }
        const uint32_t pm = ((1u << wo) - 1u) << oo;
        __ubuf__ float* dst = C13PickBank(pm, dirty, banks);
        set_vector_mask(0ULL, static_cast<uint64_t>(wo * 72));
        vadd(dst + oo * 72, dst + oo * 72, uWbRaw + p * wsP * 8, 1, 1, 1, 1, 8, 8, 8);
    }
    SetNormMask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vadd(uM0, uM0, uM1, clrR, 1, 1, 1, 8, 8, 8);
    vadd(uM2, uM2, uM3, clrR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(uM0, uM0, uM2, clrR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return true;
}

__aicore__ inline void C13ContractOuter(
    __ubuf__ float* uab, __ubuf__ float* uM0,
    __ubuf__ float* ut0, __ubuf__ float* ut1, __ubuf__ float* ut2, uint8_t q8) {
    vmul(ut0, uab + 0 * 64, uM0 + 0 * 8, q8, 1, 1, 0, 8, 0, 9);
    vmul(ut1, uab + 1 * 64, uM0 + 1 * 8, q8, 1, 1, 0, 8, 0, 9);
    vmul(ut2, uab + 2 * 64, uM0 + 2 * 8, q8, 1, 1, 0, 8, 0, 9);
    pipe_barrier(PIPE_V);
    vmla(ut0, uab + 3 * 64, uM0 + 3 * 8, q8, 1, 1, 0, 8, 0, 9);
    vmla(ut1, uab + 4 * 64, uM0 + 4 * 8, q8, 1, 1, 0, 8, 0, 9);
    vmla(ut2, uab + 5 * 64, uM0 + 5 * 8, q8, 1, 1, 0, 8, 0, 9);
    pipe_barrier(PIPE_V);
    vmla(ut0, uab + 6 * 64, uM0 + 6 * 8, q8, 1, 1, 0, 8, 0, 9);
    vmla(ut1, uab + 7 * 64, uM0 + 7 * 8, q8, 1, 1, 0, 8, 0, 9);
    vmla(ut2, uab + 8 * 64, uM0 + 8 * 8, q8, 1, 1, 0, 8, 0, 9);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut1, q8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut2, q8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunCgC13(const CgKernelArgs& args) {
    const int32_t bn = static_cast<int32_t>(args.bn);
    const int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t naiv = static_cast<int32_t>(AscendC::GetBlockNum()) * 2;
    int32_t step = (SafeCeilDiv32(bn, naiv) + 7) & ~7;
    if (step > 64) {
        step = 64;
    }
    const int32_t r0 = bid * step;
    if (r0 >= bn) {
        return;
    }
    const int32_t rows = ((bn - r0) > step) ? step : (bn - r0);
    const uint8_t cBlk = static_cast<uint8_t>((rows + 7) >> 3);
    const int32_t aosW = (args.width <= 8) ? 8 : 16;
    const uint8_t clrR = static_cast<uint8_t>((args.width * 72 + 63) >> 6);
    C13PrepareAndOuter(args, r0, rows, args.pCnt * args.loRows * 9, aosW, clrR);

    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ uint32_t* umOut = reinterpret_cast<__ubuf__ uint32_t*>(6912ULL);
    __ubuf__ float* uab = reinterpret_cast<__ubuf__ float*>(8704ULL);
    __ubuf__ float* uWbRaw = reinterpret_cast<__ubuf__ float*>(11264ULL);
    __ubuf__ float* uM0 = reinterpret_cast<__ubuf__ float*>(32768ULL);
    __ubuf__ float* uM1 = reinterpret_cast<__ubuf__ float*>(37888ULL);
    __ubuf__ float* uM2 = reinterpret_cast<__ubuf__ float*>(43008ULL);
    __ubuf__ float* uM3 = reinterpret_cast<__ubuf__ float*>(48128ULL);
    __ubuf__ float* ut0 = reinterpret_cast<__ubuf__ float*>(53248ULL);
    __ubuf__ float* ut1 = reinterpret_cast<__ubuf__ float*>(57344ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(61440ULL);
    __ubuf__ float* uoAos = reinterpret_cast<__ubuf__ float*>(65536ULL);
    __ubuf__ float* uoPack = reinterpret_cast<__ubuf__ float*>(69632ULL);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (!C13MergeWeights4Bank(
            args, reinterpret_cast<const __ubuf__ uint64_t*>(up), uWbRaw, uM0, uM1, uM2, uM3, clrR)) {
        pipe_barrier(PIPE_ALL);
        RunGeneralRows(args, r0, r0 + rows);
        return;
    }
    C13ContractOuter(uab, uM0, ut0, ut1, ut2, static_cast<uint8_t>(args.width));
    const uint16_t dstSt = (cBlk > 1) ? static_cast<uint16_t>(aosW) : 0u;
    const uint16_t srcSt = (cBlk > 1) ? 1u : 0u;
    scatter_vnchwconv_b32(VA4, VA6, cBlk, dstSt, srcSt);
    PackAndStoreOutput(args.out + r0 * args.width, uoAos, uoPack, umOut, rows, args.width, aosW);
}

#endif

}

#endif
