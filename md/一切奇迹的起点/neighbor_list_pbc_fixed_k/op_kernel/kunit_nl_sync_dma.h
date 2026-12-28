/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_SYNC_DMA_H
#define QIJI_NL_KUNIT_SYNC_DMA_H

#include "kunit_nl_types.h"

namespace qiji_nl_pbc {

class PipeSync {
public:
    template <pipe_t Src, pipe_t Dst, NlSyncEvent Ev>
    __aicore__ __attribute__((always_inline)) inline void signal() const {
        set_flag(Src, Dst, Ev);
    }

    template <pipe_t Src, pipe_t Dst, NlSyncEvent Ev>
    __aicore__ __attribute__((always_inline)) inline void await() const {
        wait_flag(Src, Dst, Ev);
    }

    template <pipe_t Src, pipe_t Dst, NlSyncEvent Ev>
    __aicore__ __attribute__((always_inline)) inline void handoff() const {
        set_flag(Src, Dst, Ev);
        wait_flag(Src, Dst, Ev);
    }

    template <pipe_t P>
    __aicore__ __attribute__((always_inline)) inline void barrier() const {
        pipe_barrier(P);
    }

    __aicore__ __attribute__((always_inline)) inline void all_cores() const {
        pipe_barrier(PIPE_ALL);
        ffts_cross_core_sync(PIPE_MTE3, nl_u16(0x0801u));
        wait_flag_dev(8);
        pipe_barrier(PIPE_ALL);
    }
};

class DmaBridge {
public:
    template <typename T>
    __aicore__ __attribute__((always_inline)) inline void load_blk(
        __ubuf__ T* dst, __gm__ T* src, int8_t sid, uint16_t nb,
        uint16_t len, uint16_t sg, uint16_t dg) const {
        copy_gm_to_ubuf(dst, src, sid, nb, len, sg, dg);
    }

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline void load_b32(
        __ubuf__ T* dst, __gm__ T* src, int8_t sid, uint16_t nb, uint32_t len,
        uint8_t lp, uint8_t rp, uint32_t sg, uint32_t dg) const {
        copy_gm_to_ubuf_align_b32(dst, src, sid, nb, len, lp, rp, sg, dg);
    }

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline void store_blk(
        __gm__ T* dst, __ubuf__ T* src, int8_t sid, uint16_t nb,
        uint16_t len, uint16_t sg, uint16_t dg) const {
        copy_ubuf_to_gm(dst, src, sid, nb, len, sg, dg);
    }

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline void store_b32(
        __gm__ T* dst, __ubuf__ T* src, int8_t sid, uint16_t nb, uint32_t len,
        uint8_t lp, uint8_t rp, uint32_t sg, uint32_t dg) const {
        copy_ubuf_to_gm_align_b32(dst, src, sid, nb, len, lp, rp, sg, dg);
    }
};

__aicore__ inline void dma_read_b32_aligned(__ubuf__ void* dst, __gm__ const void* src, uint32_t bytes) {
    DmaBridge dma;
    if (bytes == 0u) {
        return;
    }
    uint64_t addr = reinterpret_cast<uint64_t>(src);
    if (((addr | nl_u64(bytes)) & 31ULL) == 0ULL) {
        dma.load_blk(dst, const_cast<__gm__ void*>(src), 0, 1, nl_u16(bytes >> 5), 0, 0);
    } else {
        dma.load_b32(dst, const_cast<__gm__ void*>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void dma_write_b32_aligned(__gm__ void* dst, __ubuf__ void* src, uint32_t bytes) {
    DmaBridge dma;
    if (bytes == 0u) {
        return;
    }
    uint64_t addr = reinterpret_cast<uint64_t>(dst);
    if (((addr | nl_u64(bytes)) & 31ULL) == 0ULL) {
        dma.store_blk(dst, src, 0, 1, nl_u16(bytes >> 5), 0, 0);
    } else {
        dma.store_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

}

#endif
