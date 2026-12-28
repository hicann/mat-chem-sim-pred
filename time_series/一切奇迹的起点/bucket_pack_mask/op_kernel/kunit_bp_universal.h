/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_UNIVERSAL_H
#define QIJI_BP_KUNIT_UNIVERSAL_H

#include "kunit_bp_types.h"

namespace qiji_bp_dev {

struct BpUniversalPacker {
    static constexpr int64_t kOffTile = 4096LL;
    static constexpr int64_t kBufSpan = 61440LL;

    __aicore__ __attribute__((noinline, minsize)) static int32_t MatchBucket(
        int64_t len, const BpEdgeTable& tbl)
    {
        if (len > 0) {
            int64_t idx = 0;
            while (idx < tbl.count) {
                if (len <= tbl.upper[idx]) {
                    return static_cast<int32_t>(idx);
                }
                ++idx;
            }
        }
        return -1;
    }

    __aicore__ __attribute__((always_inline)) static void InitMaps(
        int32_t* bktCnt, int32_t* bktGrp, int32_t* grpBkt, int32_t* grpPos)
    {
        for (int32_t idx = 0; idx < kBpMaxBuckets; ++idx) {
            bktCnt[idx] = 0;
            bktGrp[idx] = -1;
            grpBkt[idx] = -1;
            grpPos[idx] = 0;
        }
    }

    __aicore__ __attribute__((always_inline)) static void BuildGroupMap(
        int64_t boundCount, const int32_t* bktCnt, int32_t* bktGrp, int32_t* grpBkt)
    {
        int32_t ngFound = 0;
        for (int64_t k = 0; k < boundCount; ++k) {
            if (bktCnt[k] > 0) {
                bktGrp[k] = ngFound;
                grpBkt[ngFound] = static_cast<int32_t>(k);
                ++ngFound;
            }
        }
    }

#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((noinline, minsize)) static void MoveIn(
        __ubuf__ uint8_t* ub, __gm__ const uint8_t* gm, uint32_t bytes, int32_t esz)
    {
        if (bytes == 0u) {
            return;
        }
        const uint32_t mask = bytes | static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gm));
        if ((mask & 31u) == 0u) {
            copy_gm_to_ubuf(ub, const_cast<__gm__ uint8_t*>(gm),
                            0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
            return;
        }
        if (esz == 4 && (mask & 3u) == 0u) {
            copy_gm_to_ubuf_align_b32(
                reinterpret_cast<__ubuf__ uint32_t*>(ub),
                const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(gm)),
                0, 1, bytes, 0, 0, 0, 0);
            return;
        }
        if (esz == 2 && (mask & 1u) == 0u) {
            copy_gm_to_ubuf_align_b16(
                reinterpret_cast<__ubuf__ uint16_t*>(ub),
                const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(gm)),
                0, 1, bytes, 0, 0, 0, 0);
            return;
        }
        copy_gm_to_ubuf_align_b8(ub, const_cast<__gm__ uint8_t*>(gm), 0, 1, bytes, 0, 0, 0, 0);
    }

    __aicore__ __attribute__((noinline, minsize)) static void MoveOut(
        __gm__ uint8_t* gm, __ubuf__ uint8_t* ub, uint32_t bytes, int32_t esz)
    {
        if (bytes == 0u) {
            return;
        }
        const uint32_t mask = bytes | static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gm));
        if ((mask & 31u) == 0u) {
            copy_ubuf_to_gm(gm, ub, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
            return;
        }
        if (esz == 4 && (mask & 3u) == 0u) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(gm),
                                      reinterpret_cast<__ubuf__ uint32_t*>(ub),
                                      0, 1, bytes, 0, 0, 0, 0);
            return;
        }
        if (esz == 2 && (mask & 1u) == 0u) {
            copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(gm),
                                      reinterpret_cast<__ubuf__ uint16_t*>(ub),
                                      0, 1, bytes, 0, 0, 0, 0);
            return;
        }
        copy_ubuf_to_gm_align_b8(gm, ub, 0, 1, bytes, 0, 0, 0, 0);
    }

    __aicore__ __attribute__((noinline, minsize)) static void FillRange(
        __gm__ uint8_t* gm, int64_t bytes, __ubuf__ uint8_t* ub, int64_t chunk,
        uint32_t word, int32_t esz)
    {
        if (bytes <= 0) {
            return;
        }
        const int64_t seed = (bytes < chunk) ? bytes : chunk;
        uint32_t fillWord = word;
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(ub), fillWord,
                   static_cast<uint8_t>((seed + 255) >> 8), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        int64_t cursor = 0;
        while (cursor < bytes) {
            const int64_t rem = bytes - cursor;
            const uint32_t span = static_cast<uint32_t>((rem < chunk) ? rem : chunk);
            MoveOut(gm + cursor, ub, span, esz);
            cursor += chunk;
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    __aicore__ __attribute__((noinline, minsize)) static void CountBuckets(
        __gm__ const int32_t* __restrict__ offGm, __ubuf__ int32_t* uo,
        int64_t bsz, const BpEdgeTable& tbl, int32_t* bktCnt)
    {
        int64_t base = 0;
        while (base < bsz) {
            const int64_t n = (bsz - base < kOffTile) ? (bsz - base) : kOffTile;
            copy_gm_to_ubuf_align_b32(uo, const_cast<__gm__ int32_t*>(offGm + base),
                                      0, 1, static_cast<uint32_t>((n + 1) * 4), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            int64_t j = 0;
            while (j < n) {
                const int64_t sl = static_cast<int64_t>(uo[j + 1]) - static_cast<int64_t>(uo[j]);
                const int32_t bk = MatchBucket(sl, tbl);
                if (bk >= 0) {
                    bktCnt[bk] += static_cast<int32_t>(sl);
                }
                ++j;
            }
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            base += kOffTile;
        }
    }

    __aicore__ __attribute__((noinline, minsize)) static void EmitCapsAndPad(
        __gm__ uint8_t* __restrict__ dstGm, __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ capGm, __ubuf__ int32_t* uc, __ubuf__ uint8_t* ut,
        const int32_t* bktCnt, const int32_t* grpBkt,
        int64_t wid, int64_t nwk, int64_t ng, int64_t cap, int64_t rbytes,
        uint32_t pad32, int32_t esz)
    {
        if (wid == 0 && ng > 0) {
            int64_t g = 0;
            while (g < ng) {
                uc[g] = bktCnt[grpBkt[g]];
                ++g;
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, static_cast<uint32_t>(ng * 4), 0, 0, 0, 0);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        }
        int64_t g = wid;
        while (g < ng) {
            const int64_t used = bktCnt[grpBkt[g]];
            const int64_t tail = cap - used;
            FillRange(mskGm + g * cap, used, ut, kBufSpan, 0x01010101u, 1);
            FillRange(mskGm + g * cap + used, tail, ut, kBufSpan, 0u, 1);
            FillRange(dstGm + (g * cap + used) * rbytes, tail * rbytes, ut, kBufSpan, pad32, esz);
            g += nwk;
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }

    __aicore__ __attribute__((noinline, minsize)) static void CopySeqBytes(
        __gm__ const uint8_t* __restrict__ srcPtr, __gm__ uint8_t* __restrict__ dstPtr,
        __ubuf__ uint8_t* ut, int64_t blen, int32_t esz)
    {
        int64_t p = 0;
        while (p < blen) {
            const int64_t rem = blen - p;
            const uint32_t seg = static_cast<uint32_t>((rem < kBufSpan) ? rem : kBufSpan);
            MoveIn(ut, srcPtr + p, seg, esz);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            MoveOut(dstPtr + p, ut, seg, esz);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            p += kBufSpan;
        }
    }

    __aicore__ __attribute__((always_inline)) static int32_t ScatterOneSeq(
        __gm__ const uint8_t* __restrict__ srcGm, __gm__ uint8_t* __restrict__ dstGm,
        __ubuf__ uint8_t* ut, const BpLaunchCfg& cfg, int64_t wid, int64_t nwk,
        int64_t r0, int64_t sl, int64_t rbytes, const int32_t* bktGrp, int32_t* grpPos)
    {
        if (nwk <= 0) {
            return -1;
        }
        const int32_t bk = MatchBucket(sl, cfg.tbl);
        if (bk < 0) {
            return -1;
        }
        const int32_t gi = bktGrp[bk];
        const int32_t c0 = grpPos[gi];
        grpPos[gi] = c0 + static_cast<int32_t>(sl);
        if ((static_cast<int64_t>(gi) % nwk) == wid) {
            const int64_t doff =
                (static_cast<int64_t>(gi) * cfg.cap + static_cast<int64_t>(c0)) * rbytes;
            CopySeqBytes(srcGm + r0 * rbytes, dstGm + doff, ut, sl * rbytes, cfg.esz);
        }
        return gi * static_cast<int32_t>(cfg.cap) + c0;
    }

    __aicore__ __attribute__((noinline, minsize)) static void ScatterTile(
        __gm__ const uint8_t* __restrict__ srcGm, __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm, __gm__ int32_t* __restrict__ invGm,
        __ubuf__ int32_t* uo, __ubuf__ int32_t* ui, __ubuf__ uint8_t* ut,
        const BpLaunchCfg& cfg, int64_t wid, int64_t nwk, int64_t base,
        const int32_t* bktGrp, int32_t* grpPos)
    {
        const int64_t n = (cfg.batch - base < kOffTile) ? (cfg.batch - base) : kOffTile;
        const int64_t rbytes = cfg.cols * cfg.esz;
        copy_gm_to_ubuf_align_b32(uo, const_cast<__gm__ int32_t*>(offGm + base),
                                  0, 1, static_cast<uint32_t>((n + 1) * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        for (int64_t j = 0; j < n; ++j) {
            const int64_t r0 = static_cast<int64_t>(uo[j]);
            const int64_t sl = static_cast<int64_t>(uo[j + 1]) - r0;
            const int32_t invVal =
                ScatterOneSeq(srcGm, dstGm, ut, cfg, wid, nwk, r0, sl, rbytes, bktGrp, grpPos);
            if (wid == 0) {
                ui[j] = invVal;
            }
        }
        if (wid == 0) {
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm_align_b32(
                invGm + base, ui, 0, 1, static_cast<uint32_t>(n * 4), 0, 0, 0, 0);
        }
        if (base + n < cfg.batch) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
            if (wid == 0) {
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
            }
        }
    }
#endif

    __aicore__ __attribute__((noinline, minsize)) static void Run(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        const BpLaunchCfg& cfg)
    {
#ifdef __DAV_C220_VEC__
        const int64_t nwk = BpGetWorkerCount(cfg.workers);
        const int64_t wid = BpGetWorkerId();
        if (nwk <= 0 || wid >= nwk) {
            return;
        }
        __ubuf__ int32_t* uo = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(16896);
        __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(33280);
        __ubuf__ uint8_t* ut = reinterpret_cast<__ubuf__ uint8_t*>(33792);
        int32_t bktCnt[kBpMaxBuckets];
        int32_t bktGrp[kBpMaxBuckets];
        int32_t grpBkt[kBpMaxBuckets];
        int32_t grpPos[kBpMaxBuckets];
        InitMaps(bktCnt, bktGrp, grpBkt, grpPos);
        CountBuckets(offGm, uo, cfg.batch, cfg.tbl, bktCnt);
        BuildGroupMap(cfg.tbl.count, bktCnt, bktGrp, grpBkt);
        EmitCapsAndPad(dstGm, mskGm, capGm, uc, ut, bktCnt, grpBkt, wid, nwk,
                       cfg.ng, cfg.cap, cfg.cols * cfg.esz, cfg.pad32, cfg.esz);
        for (int64_t base = 0; base < cfg.batch; base += kOffTile) {
            ScatterTile(srcGm, offGm, dstGm, invGm, uo, ui, ut, cfg, wid, nwk, base, bktGrp, grpPos);
        }
#else
        (void)srcGm;
        (void)offGm;
        (void)dstGm;
        (void)mskGm;
        (void)invGm;
        (void)capGm;
        (void)cfg;
#endif
    }
};

}

#endif
