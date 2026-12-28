/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_KP1_H
#define KUNIT_EC_KP1_H

#include "kunit_ec_vec_base.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void EcKp1WriteZeroInvAndKey(const EcKernelArgs& args, bool nodesEq1)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    __ubuf__ int32_t* inv = EcUbPtr<int32_t>(0);
    vector_dup(inv, 0, static_cast<uint8_t>((k + 63) >> 6), 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (nodesEq1) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(args.outSrc, inv, 0, 1, 4, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(args.outDst, inv, 0, 1, 4, 0, 0, 0, 0);
        EcStoreInvSlice(args.inverse, 0, reinterpret_cast<__ubuf__ uint32_t*>(inv), k);
        return;
    }
    __ubuf__ int32_t* os = EcUbPtr<int32_t>(8192);
    __ubuf__ int32_t* od = EcUbPtr<int32_t>(8224);
    copy_gm_to_ubuf_align_b32(os, const_cast<__gm__ int32_t*>(args.src), 0, 1, 4, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(od, const_cast<__gm__ int32_t*>(args.dst), 0, 1, 4, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    EcStoreInvSlice(args.inverse, 0, reinterpret_cast<__ubuf__ uint32_t*>(inv), k);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(args.outSrc, os, 0, 1, 4, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(args.outDst, od, 0, 1, 4, 0, 0, 0, 0);
}

__aicore__ inline void EcKp1TreeFoldAlign8(__ubuf__ float* aa, int32_t rows, int32_t stride)
{
    int32_t p2 = 1 << (31 - __builtin_clz(static_cast<uint32_t>(rows)));
    if (rows > p2) {
        int32_t tail = (rows - p2) * stride;
        int32_t full = tail >> 6;
        if (full > 0) {
            vadd(aa, aa, aa + p2 * stride, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
        }
        int32_t rem = tail & 63;
        if (rem > 0) {
            EcMaskNormBits((1ULL << rem) - 1ULL);
            vadd(aa + (full << 6), aa + (full << 6), aa + p2 * stride + (full << 6), 1, 1, 1, 1, 8, 8, 8);
            EcMaskNormAll();
        }
        pipe_barrier(PIPE_V);
    }
    int32_t rem = p2;
    while (rem * stride >= 128) {
        int32_t half = rem >> 1;
        vadd(aa, aa, aa + half * stride, static_cast<uint8_t>((half * stride) >> 6), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        rem = half;
    }
    while (rem > 1) {
        int32_t half = rem >> 1;
        int32_t ne = half * stride;
        EcMaskNormBits((ne >= 64) ? ~0ULL : ((1ULL << ne) - 1ULL));
        vadd(aa, aa, aa + ne, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        rem = half;
    }
    EcMaskNormAll();
}

__aicore__ inline void EcKp1ReduceD4Pair(__ubuf__ float* aa, __ubuf__ float* oo, __ubuf__ uint32_t* gidx, int32_t k)
{
    int32_t rows = k;
    if ((rows & 1) != 0) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        aa[rows * 4 + 0] = 0.0f;
        aa[rows * 4 + 1] = 0.0f;
        aa[rows * 4 + 2] = 0.0f;
        aa[rows * 4 + 3] = 0.0f;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        rows += 1;
    }
    EcKp1TreeFoldAlign8(aa, rows >> 1, 8);
    EcMaskNormBits(0xFULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(oo), gidx,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(aa)), 8, 1);
    pipe_barrier(PIPE_V);
    vadd(oo, oo, aa, 1, 1, 1, 1, 8, 8, 8);
    EcMaskNormAll();
}

__aicore__ inline void EcKp1Fast2CoreExec(const EcKernelArgs& args)
{
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t k = static_cast<int32_t>(args.numEdges);
    EcMaskNormAll();
    if (bid == 1) {
        EcKp1WriteZeroInvAndKey(args, args.numNodes == 1);
        return;
    }
    if (bid != 0) {
        return;
    }
    __ubuf__ uint32_t* gidx = EcUbPtr<uint32_t>(4160);
    __ubuf__ float* oo = EcUbPtr<float>(4192);
    __ubuf__ float* aa = EcUbPtr<float>(8192);
    if (args.fixedD == 8) {
        copy_gm_to_ubuf(aa, const_cast<__gm__ float*>(args.attr), 0, 1, static_cast<uint16_t>(k), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        EcKp1TreeFoldAlign8(aa, k, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(args.outAttr, aa, 0, 1, 1, 0, 0);
        return;
    }
    copy_gm_to_ubuf(aa, const_cast<__gm__ float*>(args.attr), 0, 1, static_cast<uint16_t>((k * 4 + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    gidx[0] = 16u;
    gidx[1] = 20u;
    gidx[2] = 24u;
    gidx[3] = 28u;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    EcKp1ReduceD4Pair(aa, oo, gidx, k);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(args.outAttr, oo, 0, 1, 16, 0, 0, 0, 0);
}

__aicore__ inline void EcKp1ReduceChunked(
    const EcKernelArgs& args, __ubuf__ float* oo, __ubuf__ float* aa, int32_t k, int32_t d, int32_t abufN)
{
    int32_t chunk = EcSafeDivI32(abufN, d);
    if (chunk < 1) {
        chunk = 1;
    }
    float zeroVal = 0.0f;
    vector_dup(oo, zeroVal, static_cast<uint8_t>((d + 63) >> 6), 1, 1, 8, 0);
    pipe_barrier(PIPE_ALL);
    for (int32_t k0 = 0; k0 < k; k0 += chunk) {
        int32_t cnt = (k - k0 < chunk) ? (k - k0) : chunk;
        copy_gm_to_ubuf_align_b32(aa, const_cast<__gm__ float*>(args.attr + k0 * d),
                                  0, 1, static_cast<uint32_t>(cnt * d * 4), 0, 0, 0, 0);
        pipe_barrier(PIPE_ALL);
        if ((d & 7) == 0) {
            int32_t rem = cnt;
            while (rem > 1) {
                int32_t half = rem >> 1;
                int32_t tail = rem - half;
                EcVaddN(aa, aa, aa + tail * d, half * d);
                pipe_barrier(PIPE_V);
                rem = tail;
            }
            EcVaddN(oo, oo, aa, d);
        } else {
            for (int32_t r = 0; r < cnt; ++r) {
                for (int32_t j = 0; j < d; ++j) {
                    oo[j] += aa[r * d + j];
                }
            }
        }
        pipe_barrier(PIPE_ALL);
    }
    copy_ubuf_to_gm_align_b32(args.outAttr, oo, 0, 1, static_cast<uint32_t>(d * 4), 0, 0, 0, 0);
}

__aicore__ inline void EcKp1FitAllReduce(
    const EcKernelArgs& args, __ubuf__ float* oo, __ubuf__ float* aa, int32_t k, int32_t d)
{
    if (((k * d) & 7) == 0) {
        copy_gm_to_ubuf(aa, const_cast<__gm__ float*>(args.attr), 0, 1, static_cast<uint16_t>((k * d) >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(aa, const_cast<__gm__ float*>(args.attr),
                                  0, 1, static_cast<uint32_t>(k * d * 4), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if ((d & 7) == 0) {
        EcKp1TreeFoldAlign8(aa, k, d);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(args.outAttr, aa, 0, 1, static_cast<uint16_t>(d >> 3), 0, 0);
        return;
    }
    if (d == 4) {
        __ubuf__ uint32_t* gidx = EcUbPtr<uint32_t>(4160);
        gidx[0] = 16u; gidx[1] = 20u; gidx[2] = 24u; gidx[3] = 28u;
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        EcKp1ReduceD4Pair(aa, oo, gidx, k);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm_align_b32(args.outAttr, oo, 0, 1, 16, 0, 0, 0, 0);
        return;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    for (int32_t j = 0; j < d; ++j) {
        float acc = 0.0f;
        for (int32_t r = 0; r < k; ++r) {
            acc += aa[r * d + j];
        }
        oo[j] = acc;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(args.outAttr, oo, 0, 1, static_cast<uint32_t>(d * 4), 0, 0, 0, 0);
}

__aicore__ inline void EcKp1Gen2CoreExec(const EcKernelArgs& args)
{
    int32_t k = static_cast<int32_t>(args.numEdges);
    int32_t d = static_cast<int32_t>(args.attrDim);
    if (k <= 0) {
        return;
    }
    int32_t bid = static_cast<int32_t>(get_block_idx());
    EcMaskNormAll();
    if (bid == 1) {
        EcKp1WriteZeroInvAndKey(args, false);
        return;
    }
    if (bid != 0 || args.hasAttr == 0) {
        return;
    }
    static constexpr int32_t kAbufN = 32768;
    __ubuf__ float* oo = EcUbPtr<float>(0);
    __ubuf__ float* aa = EcUbPtr<float>(8192);
    if (k * d > kAbufN - 8) {
        EcKp1ReduceChunked(args, oo, aa, k, d, kAbufN);
        return;
    }
    EcKp1FitAllReduce(args, oo, aa, k, d);
}

#endif

}

#endif
