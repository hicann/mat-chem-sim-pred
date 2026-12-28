/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_SMALL_VEC_H
#define QIJI_KUNIT_CG_SMALL_VEC_H

#include "kunit_cg_general.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void RunCgS1(const CgKernelArgs& args) {
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* ub = reinterpret_cast<__ubuf__ float*>(32ULL);
    __ubuf__ float* uW = reinterpret_cast<__ubuf__ float*>(64ULL);
    __ubuf__ float* uo = reinterpret_cast<__ubuf__ float*>(96ULL);
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(128ULL);

    copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(args.path), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(ua, const_cast<__gm__ float*>(args.a), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(ub, const_cast<__gm__ float*>(args.b), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(uW, const_cast<__gm__ float*>(args.w), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SetNormMask(0ULL, 1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(uo, uW, ub, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(uo, uo, ua, 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* up64 = reinterpret_cast<const __ubuf__ uint64_t*>(up);
    if ((up64[0] | up64[1]) != 0ULL) {
        pipe_barrier(PIPE_ALL);
        RunGeneralRows(args, 0, 1);
        return;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.out, uo, 0, 1, 4u, 0, 0, 0, 0);
}

__aicore__ inline void Bn1ComputeAbOuter(
    __ubuf__ float* uaB, __ubuf__ float* ubB, __ubuf__ float* uabB, int32_t kDim, int32_t w2) {
    SetNormMask(0ULL, 0xFFFFFFULL);
    if (kDim == 3) {
        if (w2 == 1) {
            vmul(uabB, uaB, ubB, 1, 1, 1, 0, 8, 8, 0);
        } else {
            vmul(uabB, ubB, uaB, 1, 1, 1, 0, 8, 8, 0);
        }
    } else if (kDim == 9) {
        vmul(uabB + 0 * 8, uaB + 0 * 8, ubB, 1, 1, 0, 1, 8, 0, 8);
        vmul(uabB + 3 * 8, uaB + 1 * 8, ubB, 1, 1, 0, 1, 8, 0, 8);
        vmul(uabB + 6 * 8, uaB + 2 * 8, ubB, 1, 1, 0, 1, 8, 0, 8);
    } else {
        SetNormMask(0ULL, 0xFFULL);
        vmul(uabB, uaB, ubB, 1, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ inline void Bn1ContractWeights(
    __ubuf__ float* uWb, __ubuf__ float* uabB,
    __ubuf__ float* uacc0, __ubuf__ float* uacc1, __ubuf__ float* uacc2,
    int32_t kDim, uint8_t tr) {
    SetNormMask(0ULL, 0xFFULL);
    if (kDim == 3) {
        vmul(uacc0, uWb + 0 * 8, uabB + 0 * 8, tr, 1, 1, 1, 1, 3, 0);
        vmul(uacc1, uWb + 1 * 8, uabB + 1 * 8, tr, 1, 1, 1, 1, 3, 0);
        vmul(uacc2, uWb + 2 * 8, uabB + 2 * 8, tr, 1, 1, 1, 1, 3, 0);
        pipe_barrier(PIPE_V);
        vadd(uacc0, uacc0, uacc1, tr, 1, 1, 1, 1, 1, 1);
        pipe_barrier(PIPE_V);
        vadd(uacc0, uacc0, uacc2, tr, 1, 1, 1, 1, 1, 1);
    } else if (kDim == 9) {
        vmul(uacc0, uWb + 0 * 8, uabB + 0 * 8, tr, 1, 1, 1, 1, 9, 0);
        vmul(uacc1, uWb + 1 * 8, uabB + 1 * 8, tr, 1, 1, 1, 1, 9, 0);
        vmul(uacc2, uWb + 2 * 8, uabB + 2 * 8, tr, 1, 1, 1, 1, 9, 0);
        pipe_barrier(PIPE_V);
        vmla(uacc0, uWb + 3 * 8, uabB + 3 * 8, tr, 1, 1, 1, 1, 9, 0);
        vmla(uacc1, uWb + 4 * 8, uabB + 4 * 8, tr, 1, 1, 1, 1, 9, 0);
        vmla(uacc2, uWb + 5 * 8, uabB + 5 * 8, tr, 1, 1, 1, 1, 9, 0);
        pipe_barrier(PIPE_V);
        vmla(uacc0, uWb + 6 * 8, uabB + 6 * 8, tr, 1, 1, 1, 1, 9, 0);
        vmla(uacc1, uWb + 7 * 8, uabB + 7 * 8, tr, 1, 1, 1, 1, 9, 0);
        vmla(uacc2, uWb + 8 * 8, uabB + 8 * 8, tr, 1, 1, 1, 1, 9, 0);
        pipe_barrier(PIPE_V);
        vadd(uacc0, uacc0, uacc1, tr, 1, 1, 1, 1, 1, 1);
        pipe_barrier(PIPE_V);
        vadd(uacc0, uacc0, uacc2, tr, 1, 1, 1, 1, 1, 1);
    } else {
        vmul(uacc0, uWb, uabB, tr, 1, 1, 1, 1, 1, 0);
    }
}

__aicore__ inline bool Bn1AccumPaths(
    const CgKernelArgs& args, const __ubuf__ uint64_t* up64,
    __ubuf__ float* uacc0, __ubuf__ float* uoSum, __ubuf__ float*& srcPack) {
    if (args.pCnt == 1) {
        int32_t wo = 0;
        uint32_t oab = 0u;
        int32_t oo = 0;
        DecodePathEntry(up64, 0, wo, oab, oo);
        srcPack = uacc0;
        return (oab == 0u && oo == 0 && wo == args.width);
    }
    pipe_barrier(PIPE_V);
    srcPack = uoSum;
    return AccumPathsStrided(args, up64, uacc0, uoSum, 8, 1);
}

__aicore__ inline void Bn1LoadAndBroadcast(
    const CgKernelArgs& args, int32_t kDim, int32_t totR) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(256ULL);
    __ubuf__ float* ub = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ float* uW = reinterpret_cast<__ubuf__ float*>(768ULL);
    __ubuf__ float* uaB = reinterpret_cast<__ubuf__ float*>(1792ULL);
    __ubuf__ float* ubB = reinterpret_cast<__ubuf__ float*>(2048ULL);
    __ubuf__ float* uabB = reinterpret_cast<__ubuf__ float*>(2304ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(2816ULL);
    __ubuf__ float* uoSum = reinterpret_cast<__ubuf__ float*>(10752ULL);
    __ubuf__ uint32_t* umask = reinterpret_cast<__ubuf__ uint32_t*>(12032ULL);

    copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(args.path),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(args.pCnt * 16)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(ua, const_cast<__gm__ float*>(args.a), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(ub, const_cast<__gm__ float*>(args.b), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(uW, const_cast<__gm__ float*>(args.w),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(totR * kDim * 4)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    umask[0] = 0x01010101u;
    umask[1] = 0x01010101u;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    SetNormMask(-1ULL, -1ULL);
    float zeroVal = 0.0f;
    if (args.pCnt > 1) {
        vector_dup(uoSum, zeroVal, 2, 1, 1, 8, 0);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uaB), reinterpret_cast<__ubuf__ uint32_t*>(ua), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(ubB), reinterpret_cast<__ubuf__ uint32_t*>(ub), 1, 8, 1);
    pipe_barrier(PIPE_V);
    Bn1ComputeAbOuter(uaB, ubB, uabB, kDim, args.w2);
    SetNormMask(-1ULL, -1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uWb), reinterpret_cast<__ubuf__ uint32_t*>(uW),
          1, 8, static_cast<uint8_t>((totR * kDim + 7) >> 3));
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunCgBn1(const CgKernelArgs& args) {
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    const int32_t kDim = args.w1 * args.w2;
    const int32_t totR = args.pCnt * args.loRows;
    Bn1LoadAndBroadcast(args, kDim, totR);

    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uabB = reinterpret_cast<__ubuf__ float*>(2304ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(2816ULL);
    __ubuf__ float* uacc0 = reinterpret_cast<__ubuf__ float*>(7680ULL);
    __ubuf__ float* uacc1 = reinterpret_cast<__ubuf__ float*>(8704ULL);
    __ubuf__ float* uacc2 = reinterpret_cast<__ubuf__ float*>(9728ULL);
    __ubuf__ float* uoSum = reinterpret_cast<__ubuf__ float*>(10752ULL);
    __ubuf__ float* uo = reinterpret_cast<__ubuf__ float*>(11776ULL);
    __ubuf__ uint32_t* umask = reinterpret_cast<__ubuf__ uint32_t*>(12032ULL);

    Bn1ContractWeights(uWb, uabB, uacc0, uacc1, uacc2, kDim, static_cast<uint8_t>(totR));
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ float* srcPack = uacc0;
    if (!Bn1AccumPaths(args, reinterpret_cast<const __ubuf__ uint64_t*>(up), uacc0, uoSum, srcPack)) {
        SetNormMask(-1ULL, -1ULL);
        pipe_barrier(PIPE_ALL);
        RunGeneralRows(args, 0, 1);
        return;
    }
    SetNormMask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(uo), reinterpret_cast<__ubuf__ uint32_t*>(srcPack),
              umask, static_cast<uint16_t>((args.width + 7) >> 3), 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.out, uo, 0, 1, static_cast<uint32_t>(args.width * 4), 0, 0, 0, 0);
}

__aicore__ inline void ContractW1Rows(
    __ubuf__ float* uaSoa, __ubuf__ float* ubSoa, __ubuf__ float* uWb,
    __ubuf__ float* ut0, __ubuf__ float* ut1, __ubuf__ float* ut2, int32_t pCnt) {
    SetNormMask(0ULL, (pCnt == 1) ? 0xFFULL : 0xFFFFULL);
    vmul(ut0, ubSoa + 0, uWb + 0 * 8, 1, 1, 0, 9, 8, 0, 72);
    vmul(ut1, ubSoa + 0, uWb + 3 * 8, 1, 1, 0, 9, 8, 0, 72);
    vmul(ut2, ubSoa + 0, uWb + 6 * 8, 1, 1, 0, 9, 8, 0, 72);
    pipe_barrier(PIPE_V);
    vmla(ut0, ubSoa + 24, uWb + 1 * 8, 1, 1, 0, 9, 8, 0, 72);
    vmla(ut1, ubSoa + 24, uWb + 4 * 8, 1, 1, 0, 9, 8, 0, 72);
    vmla(ut2, ubSoa + 24, uWb + 7 * 8, 1, 1, 0, 9, 8, 0, 72);
    pipe_barrier(PIPE_V);
    vmla(ut0, ubSoa + 48, uWb + 2 * 8, 1, 1, 0, 9, 8, 0, 72);
    vmla(ut1, ubSoa + 48, uWb + 5 * 8, 1, 1, 0, 9, 8, 0, 72);
    vmla(ut2, ubSoa + 48, uWb + 8 * 8, 1, 1, 0, 9, 8, 0, 72);
    pipe_barrier(PIPE_V);
    vmul(ut0, ut0, uaSoa + 0, 1, 1, 1, 0, 8, 8, 0);
    vmul(ut1, ut1, uaSoa + 24, 1, 1, 1, 0, 8, 8, 0);
    vmul(ut2, ut2, uaSoa + 48, 1, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ut0, ut0, ut2, 1, 1, 1, 1, 8, 8, 8);
    if (pCnt == 2) {
        pipe_barrier(PIPE_V);
        SetNormMask(0ULL, 0xFFULL);
        vadd(ut0, ut0, ut0 + 8, 1, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ inline void W1LoadAndPrepare(const CgKernelArgs& args, int32_t bn) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(128ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(384ULL);
    __ubuf__ float* uWRaw = reinterpret_cast<__ubuf__ float*>(640ULL);
    __ubuf__ uint64_t* umP3 = reinterpret_cast<__ubuf__ uint64_t*>(896ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(1152ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(2048ULL);

    copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(args.path), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint16_t abBlk = CeilBlocks32(static_cast<uint32_t>(bn * 12));
    copy_gm_to_ubuf(uaRaw, const_cast<__gm__ float*>(args.a), 0, 1, abBlk, 0, 0);
    copy_gm_to_ubuf(ubRaw, const_cast<__gm__ float*>(args.b), 0, 1, abBlk, 0, 0);
    copy_gm_to_ubuf(uWRaw, const_cast<__gm__ float*>(args.w),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(args.pCnt * 36)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitPerm3Mask(umP3, false);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SetNormMask(-1ULL, -1ULL);
    Deinterleave3Comp(uaSoa, uaRaw, umP3, 24, 1);
    Deinterleave3Comp(ubSoa, ubRaw, umP3, 24, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uWb), reinterpret_cast<__ubuf__ uint32_t*>(uWRaw),
          1, 8, static_cast<uint8_t>((args.pCnt * 9 + 7) >> 3));
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunCgW1(const CgKernelArgs& args) {
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    const int32_t bn = static_cast<int32_t>(args.bn);
    W1LoadAndPrepare(args, bn);
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uaSoa = reinterpret_cast<__ubuf__ float*>(1152ULL);
    __ubuf__ float* ubSoa = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float* uWb = reinterpret_cast<__ubuf__ float*>(2048ULL);
    __ubuf__ float* ut0 = reinterpret_cast<__ubuf__ float*>(3072ULL);
    __ubuf__ float* ut1 = reinterpret_cast<__ubuf__ float*>(3328ULL);
    __ubuf__ float* ut2 = reinterpret_cast<__ubuf__ float*>(3584ULL);

    ContractW1Rows(uaSoa, ubSoa, uWb, ut0, ut1, ut2, args.pCnt);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* up64 = reinterpret_cast<const __ubuf__ uint64_t*>(up);
    uint64_t badP = up64[0] | up64[1];
    if (args.pCnt == 2) {
        badP |= (up64[2] | up64[3]);
    }
    if (badP != 0ULL) {
        SetNormMask(-1ULL, -1ULL);
        pipe_barrier(PIPE_ALL);
        RunGeneralRows(args, 0, args.bn);
        return;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.out, ut0, 0, 1, static_cast<uint32_t>(bn * 4), 0, 0, 0, 0);
}

#endif

}

#endif
