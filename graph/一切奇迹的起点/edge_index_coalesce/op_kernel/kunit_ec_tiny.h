/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_TINY_H
#define KUNIT_EC_TINY_H

#include "kunit_ec_vec_base.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void EcTinyPackAndSort3(
    __ubuf__ const int32_t* sp, __ubuf__ const int32_t* tp, uint64_t& k0, uint64_t& k1, uint64_t& k2)
{
    k0 = (static_cast<uint64_t>(static_cast<uint32_t>(sp[0])) << 33) |
         (static_cast<uint64_t>(static_cast<uint32_t>(tp[0])) << 2) | 0ULL;
    k1 = (static_cast<uint64_t>(static_cast<uint32_t>(sp[1])) << 33) |
         (static_cast<uint64_t>(static_cast<uint32_t>(tp[1])) << 2) | 1ULL;
    k2 = (static_cast<uint64_t>(static_cast<uint32_t>(sp[2])) << 33) |
         (static_cast<uint64_t>(static_cast<uint32_t>(tp[2])) << 2) | 2ULL;
    uint64_t tk = 0ULL;
    if (k0 > k1) { tk = k0; k0 = k1; k1 = tk; }
    if (k1 > k2) { tk = k1; k1 = k2; k2 = tk; }
    if (k0 > k1) { tk = k0; k0 = k1; k1 = tk; }
}

__aicore__ inline void EcTinyEmit3Attr(
    __ubuf__ const float* ap, __ubuf__ float* oop, int32_t p0, int32_t p1, int32_t p2, bool eq01, bool eq12)
{
    float a0 = ap[p0];
    float a1 = ap[p1];
    float a2 = ap[p2];
    if (eq01) {
        oop[0] = eq12 ? (a0 + a1 + a2) : (a0 + a1);
        if (!eq12) { oop[1] = a2; }
        return;
    }
    oop[0] = a0;
    oop[1] = eq12 ? (a1 + a2) : a1;
    if (!eq12) { oop[2] = a2; }
}

__aicore__ inline void EcTinyFixed3AttrExec(const EcKernelArgs& args)
{
    __ubuf__ int32_t* sp = EcUbPtr<int32_t>(0);
    __ubuf__ int32_t* tp = EcUbPtr<int32_t>(32);
    __ubuf__ float* ap = EcUbPtr<float>(64);
    __ubuf__ int32_t* invp = EcUbPtr<int32_t>(96);
    __ubuf__ int32_t* osp = EcUbPtr<int32_t>(128);
    __ubuf__ int32_t* odp = EcUbPtr<int32_t>(160);
    __ubuf__ float* oop = EcUbPtr<float>(192);
    copy_gm_to_ubuf(sp, const_cast<__gm__ int32_t*>(args.src), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(tp, const_cast<__gm__ int32_t*>(args.dst), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(ap, const_cast<__gm__ float*>(args.attr), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint64_t k0 = 0ULL;
    uint64_t k1 = 0ULL;
    uint64_t k2 = 0ULL;
    EcTinyPackAndSort3(sp, tp, k0, k1, k2);
    int32_t p0 = static_cast<int32_t>(k0 & 3ULL);
    int32_t p1 = static_cast<int32_t>(k1 & 3ULL);
    int32_t p2 = static_cast<int32_t>(k2 & 3ULL);
    bool eq01 = ((k0 ^ k1) >> 2) == 0ULL;
    bool eq12 = ((k1 ^ k2) >> 2) == 0ULL;
    int32_t g1 = eq01 ? 0 : 1;
    int32_t g2 = eq12 ? g1 : (g1 + 1);
    invp[p0] = 0; invp[p1] = g1; invp[p2] = g2;
    osp[0] = static_cast<int32_t>(k0 >> 33);
    odp[0] = static_cast<int32_t>((k0 >> 2) & 0x7FFFFFFFULL);
    if (!eq01) { osp[1] = static_cast<int32_t>(k1 >> 33); odp[1] = static_cast<int32_t>((k1 >> 2) & 0x7FFFFFFFULL); }
    if (!eq12) { osp[g2] = static_cast<int32_t>(k2 >> 33); odp[g2] = static_cast<int32_t>((k2 >> 2) & 0x7FFFFFFFULL); }
    EcTinyEmit3Attr(ap, oop, p0, p1, p2, eq01, eq12);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    uint32_t kpBytes = static_cast<uint32_t>(args.numUnique * 4);
    copy_ubuf_to_gm_align_b32(args.inverse, invp, 0, 1, 12, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outSrc, osp, 0, 1, kpBytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outDst, odp, 0, 1, kpBytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outAttr, oop, 0, 1, kpBytes, 0, 0, 0, 0);
}

__aicore__ inline void EcTinyRawScalarSum(
    __ubuf__ float* ap, __ubuf__ float* oop, const int32_t* perm, const int32_t* starts, int32_t kp, int32_t d)
{
    for (int32_t m = 0; m < kp; ++m) {
        int32_t st = starts[m];
        int32_t ed = starts[m + 1];
        for (int32_t j = 0; j < d; ++j) {
            float sum = ap[perm[st] * d + j];
            for (int32_t q = st + 1; q < ed; ++q) {
                sum += ap[perm[q] * d + j];
            }
            oop[m * d + j] = sum;
        }
    }
}

__aicore__ inline void EcTinyRawStreamAttr(
    const EcKernelArgs& args, __ubuf__ float* ap, __ubuf__ float* oop,
    const int32_t* perm, const int32_t* starts, int32_t kp, int32_t d)
{
    EcMaskNormAll();
    pipe_barrier(PIPE_ALL);
    float zeroVal = 0.0f;
    for (int32_t m = 0; m < kp; ++m) {
        int32_t st = starts[m];
        int32_t ed = starts[m + 1];
        EcMaskCount(d);
        vector_dup(oop, zeroVal, 1, 1, 1, 8, 0);
        EcMaskNormAll();
        pipe_barrier(PIPE_ALL);
        for (int32_t q = st; q < ed; ++q) {
            copy_gm_to_ubuf_align_b32(ap, const_cast<__gm__ float*>(args.attr + perm[q] * d),
                                      0, 1, static_cast<uint32_t>(d * 4), 0, 0, 0, 0);
            pipe_barrier(PIPE_ALL);
            EcVaddN(oop, oop, ap, d);
            pipe_barrier(PIPE_ALL);
        }
        copy_ubuf_to_gm_align_b32(args.outAttr + m * d, oop, 0, 1, static_cast<uint32_t>(d * 4), 0, 0, 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void EcTinySortAndGroup(
    __ubuf__ const int32_t* sp, __ubuf__ const int32_t* tp,
    __ubuf__ int32_t* invp, __ubuf__ int32_t* osp, __ubuf__ int32_t* odp,
    int32_t* perm, int32_t* starts, int32_t k, int32_t kp)
{
    int32_t sv[8];
    int32_t tv[8];
    for (int32_t i = 0; i < k; ++i) {
        sv[i] = sp[i];
        tv[i] = tp[i];
        perm[i] = i;
    }
    for (int32_t i = 1; i < k; ++i) {
        int32_t key = perm[i];
        int32_t sk = sv[key];
        int32_t dk = tv[key];
        int32_t j = i - 1;
        while (j >= 0 && (sv[perm[j]] > sk || (sv[perm[j]] == sk && tv[perm[j]] > dk))) {
            perm[j + 1] = perm[j];
            --j;
        }
        perm[j + 1] = key;
    }
    int32_t g = -1;
    int32_t ps = -1;
    int32_t pd = -1;
    for (int32_t q = 0; q < k; ++q) {
        int32_t p = perm[q];
        if (q == 0 || sv[p] != ps || tv[p] != pd) {
            ++g;
            osp[g] = sv[p];
            odp[g] = tv[p];
            starts[g] = q;
            ps = sv[p];
            pd = tv[p];
        }
        invp[p] = g;
    }
    starts[kp] = k;
}

__aicore__ inline void EcTinyCommitRawOut(
    const EcKernelArgs& args, __ubuf__ int32_t* invp, __ubuf__ int32_t* osp, __ubuf__ int32_t* odp,
    __ubuf__ float* ap, __ubuf__ float* oop, const int32_t* perm, const int32_t* starts,
    int32_t k, int32_t kp, int32_t d, bool hasAttr, bool localA)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.inverse, invp, 0, 1, static_cast<uint32_t>(k * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outSrc, osp, 0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outDst, odp, 0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
    if (localA) {
        copy_ubuf_to_gm_align_b32(args.outAttr, oop, 0, 1, static_cast<uint32_t>(kp * d * 4), 0, 0, 0, 0);
    } else if (hasAttr) {
        EcTinyRawStreamAttr(args, ap, oop, perm, starts, kp, d);
    }
}

__aicore__ inline void EcTinyRawExec(const EcKernelArgs& args)
{
    if (get_block_idx() != 0 || args.numEdges <= 0) {
        return;
    }
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t kp = static_cast<int32_t>(args.numUnique);
    int32_t d = static_cast<int32_t>(args.attrDim);
    bool hasAttr = (args.hasAttr != 0);
    if (k == 3 && hasAttr && d == 1) {
        EcTinyFixed3AttrExec(args);
        return;
    }
    __ubuf__ int32_t* sp = EcUbPtr<int32_t>(0);
    __ubuf__ int32_t* tp = EcUbPtr<int32_t>(32);
    __ubuf__ int32_t* invp = EcUbPtr<int32_t>(64);
    __ubuf__ int32_t* osp = EcUbPtr<int32_t>(96);
    __ubuf__ int32_t* odp = EcUbPtr<int32_t>(128);
    __ubuf__ float* ap = EcUbPtr<float>(256);
    __ubuf__ float* oop = EcUbPtr<float>(256 + 8192);
    uint32_t kbytes = static_cast<uint32_t>(k * 4);
    copy_gm_to_ubuf_align_b32(sp, const_cast<__gm__ int32_t*>(args.src), 0, 1, kbytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(tp, const_cast<__gm__ int32_t*>(args.dst), 0, 1, kbytes, 0, 0, 0, 0);
    bool localA = hasAttr && (k * d <= 2048);
    if (localA) {
        copy_gm_to_ubuf_align_b32(ap, const_cast<__gm__ float*>(args.attr),
                                  0, 1, static_cast<uint32_t>(k * d * 4), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t perm[8];
    int32_t starts[9];
    EcTinySortAndGroup(sp, tp, invp, osp, odp, perm, starts, k, kp);
    if (localA) {
        EcTinyRawScalarSum(ap, oop, perm, starts, kp, d);
    }
    EcTinyCommitRawOut(args, invp, osp, odp, ap, oop, perm, starts, k, kp, d, hasAttr, localA);
}

#endif

}

#endif
