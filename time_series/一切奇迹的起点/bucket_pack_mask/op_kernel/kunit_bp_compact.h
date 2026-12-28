/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_COMPACT_H
#define QIJI_BP_KUNIT_COMPACT_H

#include "kunit_bp_codec.h"

namespace qiji_bp_dev {

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline void BpIdentCompactData(
    __gm__ const uint8_t* __restrict__ srcGm,
    __gm__ uint8_t* __restrict__ dstGm,
    __gm__ uint8_t* __restrict__ mskGm,
    __gm__ int32_t* __restrict__ capGm,
    uint64_t cfg)
{
    const uint32_t mode = static_cast<uint32_t>((cfg >> 48) & 0xFFu);
    const uint32_t bytes = static_cast<uint32_t>(cfg & 0xFFFFFFFFULL);
    const int32_t rows = static_cast<int32_t>((cfg >> 32) & 0xFFFFu);
    __ubuf__ uint64_t* um = reinterpret_cast<__ubuf__ uint64_t*>(0);
    __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(128);
    __ubuf__ uint8_t* up = reinterpret_cast<__ubuf__ uint8_t*>(256);

    copy_gm_to_ubuf(up, const_cast<__gm__ uint8_t*>(srcGm),
                    0, 1, static_cast<uint16_t>((bytes + 31u) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

    BpMaskCodec::FillOnesFast(um, rows);
    uc[0] = rows;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);

    if ((mode & 2u) != 0u) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(mskGm),
                                  reinterpret_cast<__ubuf__ uint32_t*>(um),
                                  0, 1, static_cast<uint32_t>(rows), 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(mskGm, reinterpret_cast<__ubuf__ uint8_t*>(um),
                                 0, 1, static_cast<uint32_t>(rows), 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, 4, 0, 0, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    if ((mode & 1u) != 0u) {
        copy_ubuf_to_gm(dstGm, up, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dstGm),
                                  reinterpret_cast<__ubuf__ uint32_t*>(up),
                                  0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void BpIdentCompactMetaFast(
    __gm__ const int32_t* __restrict__ offGm, __ubuf__ int32_t* ui)
{
    __gm__ const uint64_t* p64 = reinterpret_cast<__gm__ const uint64_t*>(offGm);
    const uint64_t q0 = p64[0];
    const uint64_t q1 = p64[1];
    const uint64_t q2 = p64[2];
    const uint64_t q3 = p64[3];
    const int32_t a0 = static_cast<int32_t>(q0);
    const int32_t a1 = static_cast<int32_t>(q0 >> 32);
    const int32_t a2 = static_cast<int32_t>(q1);
    const int32_t a3 = static_cast<int32_t>(q1 >> 32);
    const int32_t a4 = static_cast<int32_t>(q2);
    const int32_t a5 = static_cast<int32_t>(q2 >> 32);
    const int32_t a6 = static_cast<int32_t>(q3);
    const int32_t a7 = static_cast<int32_t>(q3 >> 32);
    ui[0] = (a1 > a0) ? a0 : -1;
    ui[1] = (a2 > a1) ? a1 : -1;
    ui[2] = (a3 > a2) ? a2 : -1;
    ui[3] = (a4 > a3) ? a3 : -1;
    ui[4] = (a5 > a4) ? a4 : -1;
    ui[5] = (a6 > a5) ? a5 : -1;
    ui[6] = (a7 > a6) ? a6 : -1;
}

__aicore__ __attribute__((always_inline)) inline void BpIdentCompactMeta(
    __gm__ const int32_t* __restrict__ offGm,
    __gm__ int32_t* __restrict__ invGm,
    uint64_t cfg)
{
    const uint32_t mode = static_cast<uint32_t>((cfg >> 48) & 0xFFu);
    const int32_t bsz = static_cast<int32_t>((cfg >> 56) & 0xFFu);
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(0);
    if ((mode & 8u) != 0u) {
        BpIdentCompactMetaFast(offGm, ui);
    } else {
        int32_t prev = offGm[0];
        int32_t i = 0;
        do {
            const int32_t cur = offGm[i + 1];
            ui[i] = (cur > prev) ? prev : -1;
            prev = cur;
            ++i;
        } while (i < bsz);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(invGm, ui, 0, 1, static_cast<uint32_t>(bsz * 4), 0, 0, 0, 0);
}
#endif

__aicore__ __attribute__((always_inline)) inline void BpRunIdentCompact(
    __gm__ const uint8_t* __restrict__ srcGm,
    __gm__ const int32_t* __restrict__ offGm,
    __gm__ uint8_t* __restrict__ dstGm,
    __gm__ uint8_t* __restrict__ mskGm,
    __gm__ int32_t* __restrict__ invGm,
    __gm__ int32_t* __restrict__ capGm,
    uint64_t cfg, int64_t workers)
{
#ifdef __DAV_C220_VEC__
    const int64_t wid = BpGetWorkerId();
    const int64_t nwk = BpGetWorkerCount(workers);
    if (wid == 0) {
        BpIdentCompactData(srcGm, dstGm, mskGm, capGm, cfg);
        if (nwk == 1) {
            BpSyncAllPipes();
            BpIdentCompactMeta(offGm, invGm, cfg);
        }
    } else if (wid == 1) {
        BpIdentCompactMeta(offGm, invGm, cfg);
    }
#else
    (void)srcGm;
    (void)offGm;
    (void)dstGm;
    (void)mskGm;
    (void)invGm;
    (void)capGm;
    (void)cfg;
    (void)workers;
#endif
}

}

#endif
