/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "revin_norm_common.h"

namespace revin_v9 {

namespace l1_ub {
constexpr uint32_t TILE = 8192u;
constexpr uint32_t UB_X0 = 0x00000u;
constexpr uint32_t UB_X1 = 0x08100u;
constexpr uint32_t UB_Z0 = 0x10200u;
constexpr uint32_t UB_Z1 = 0x18300u;
constexpr uint32_t UB_B0 = 0x20400u;
constexpr uint32_t UB_Y0 = 0x28500u;
}  // namespace l1_ub

__aicore__ inline void RunL1TinyRaw(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout, uint32_t total) {
    RvResetMask();
    constexpr uint32_t UB_X = 0x0000u;
    constexpr uint32_t UB_Z = 0x8300u;
    uint32_t bytes = total << 2;
    uint8_t reps = static_cast<uint8_t>((total + 63u) >> 6);
    copy_gm_to_ubuf_align_b32(RvUb<float, UB_X>(), reinterpret_cast<__gm__ float*>(x), 0, 1, bytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(mean), RvUb<float, UB_X>(), 0, 1, bytes, 0, 0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vsub(RvUb<float, UB_Z>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), reps, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(sdout), RvUb<float, UB_Z>(), 0, 1, bytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(y), RvUb<float, UB_Z>(), 0, 1, bytes, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RvL1PrefetchNext(
    __gm__ float* xGm, uint64_t start, uint64_t count, uint64_t ti, uint64_t nxtOff, uint32_t slot, event_t evNxt) {
    if (ti >= 1ULL) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt);
    }
    uint32_t nNxt = (count - nxtOff > l1_ub::TILE) ? l1_ub::TILE : static_cast<uint32_t>(count - nxtOff);
    RvLoadF32Fast(slot ? l1_ub::UB_X0 : l1_ub::UB_X1, xGm + start + nxtOff, nNxt);
    set_flag(PIPE_MTE2, PIPE_V, evNxt);
    set_flag(PIPE_MTE2, PIPE_MTE3, slot ? EVENT_ID2 : EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void RvL1GenNoAff(
    __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm, uint64_t start, uint64_t count) {
    uint64_t nTiles = (count + l1_ub::TILE - 1ULL) / l1_ub::TILE;
    uint32_t n0 = (count > l1_ub::TILE) ? l1_ub::TILE : static_cast<uint32_t>(count);
    RvLoadF32Fast(l1_ub::UB_X0, xGm + start, n0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    uint64_t off = 0ULL;
    for (uint64_t ti = 0ULL; ti < nTiles; ++ti) {
        uint32_t slot = static_cast<uint32_t>(ti & 1ULL);
        uint32_t n = (count - off > l1_ub::TILE) ? l1_ub::TILE : static_cast<uint32_t>(count - off);
        uint32_t xCur = slot ? l1_ub::UB_X1 : l1_ub::UB_X0;
        uint32_t zCur = slot ? l1_ub::UB_Z1 : l1_ub::UB_Z0;
        event_t evCur = slot ? EVENT_ID1 : EVENT_ID0;
        event_t evNxt = slot ? EVENT_ID0 : EVENT_ID1;
        event_t evM3 = slot ? EVENT_ID3 : EVENT_ID2;
        uint64_t nxtOff = off + n;
        if (ti + 1ULL < nTiles) {
            RvL1PrefetchNext(xGm, start, count, ti, nxtOff, slot, evNxt);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, evM3);
        RvStoreF32Fast(mGm + start + off, xCur, n);
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint32_t reps = (n + 63u) >> 6;
        vsub(RvUbAt<float>(zCur), RvUbAt<float>(xCur), RvUbAt<float>(xCur),
             static_cast<uint8_t>(reps), 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, evCur);
        wait_flag(PIPE_V, PIPE_MTE3, evCur);
        RvStoreF32Fast(sGm + start + off, zCur, n);
        RvStoreF32Fast(yGm + start + off, zCur, n);
        if (ti + 2ULL < nTiles) {
            set_flag(PIPE_MTE3, PIPE_MTE2, evCur);
        }
        off = nxtOff;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvL1GenAff(
    __gm__ float* xGm, __gm__ float* bGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm,
    uint32_t C, uint64_t start, uint64_t count) {
    uint64_t off = 0ULL;
    while (off < count) {
        uint64_t gPos = start + off;
        uint32_t cCur = static_cast<uint32_t>(gPos % C);
        uint32_t seg = C - cCur;
        uint64_t remC = count - off;
        uint32_t n = (remC < seg) ? static_cast<uint32_t>(remC) : seg;
        if (n > l1_ub::TILE) {
            n = l1_ub::TILE;
        }
        RvLoadF32Fast(l1_ub::UB_X0, xGm + gPos, n);
        RvLoadF32Fast(l1_ub::UB_B0, bGm + cCur, n);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        RvStoreF32Fast(mGm + gPos, l1_ub::UB_X0, n);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        uint32_t reps = (n + 63u) >> 6;
        vsub(RvUb<float, l1_ub::UB_Z0>(), RvUb<float, l1_ub::UB_X0>(), RvUb<float, l1_ub::UB_X0>(),
             static_cast<uint8_t>(reps), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, l1_ub::UB_Y0>(), RvUb<float, l1_ub::UB_Z0>(), RvUb<float, l1_ub::UB_B0>(),
             static_cast<uint8_t>(reps), 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RvStoreF32Fast(sGm + gPos, l1_ub::UB_Z0, n);
        RvStoreF32Fast(yGm + gPos, l1_ub::UB_Y0, n);
        off += n;
        if (off < count) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

template <bool AFF>
__aicore__ inline void RunL1GenRaw(GM_ADDR x, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout,
                                   uint32_t B, uint32_t C, uint32_t cacheMode) {
    RvResetMask();
    x = RvAlterReadNC(x, cacheMode);
    y = RvAlterWriteNC(y, cacheMode);
    mean = RvAlterWriteNC(mean, cacheMode);
    sdout = RvAlterWriteNC(sdout, cacheMode);

    uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num());
    const uint32_t safeBlkNum = (blkNum > 0u) ? blkNum : 1u;
    uint64_t total = static_cast<uint64_t>(B) * C;
    uint64_t per = total / safeBlkNum;
    uint64_t rem = total % safeBlkNum;
    uint64_t start = blkIdx * per + (blkIdx < rem ? blkIdx : rem);
    uint64_t count = per + (blkIdx < rem ? 1ULL : 0ULL);
    if (count == 0ULL) {
        return;
    }

    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout);
    if constexpr (!AFF) {
        (void)beta;
        RvL1GenNoAff(xGm, yGm, mGm, sGm, start, count);
    } else {
        RvL1GenAff(xGm, reinterpret_cast<__gm__ float*>(beta), yGm, mGm, sGm, C, start, count);
    }
}

}  // namespace revin_v9
