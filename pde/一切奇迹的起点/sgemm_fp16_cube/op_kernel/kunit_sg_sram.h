/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_SRAM_H
#define KUNIT_SG_SRAM_H

#include "kunit_sg_types.h"

namespace sg_kunit {

#ifdef __DAV_C220_CUBE__
struct SgCubeArena {
    __aicore__ static inline __cbuf__ float* MicroA1()
    {
        return reinterpret_cast<__cbuf__ float*>(16384ULL);
    }
    __aicore__ static inline __cbuf__ float* MicroB1()
    {
        return reinterpret_cast<__cbuf__ float*>(49152ULL);
    }
    __aicore__ static inline __cbuf__ float* SwizA1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>(static_cast<uint64_t>(s) * 16384ULL);
    }
    __aicore__ static inline __cbuf__ float* SwizB1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>(81920ULL + static_cast<uint64_t>(s) * 32768ULL);
    }
    __aicore__ static inline __cbuf__ float* SwizDualB1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>(65536ULL + static_cast<uint64_t>(s) * 65536ULL);
    }
    __aicore__ static inline __cbuf__ float* ReuseA1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>((s & 1) ? 32768ULL : 0ULL);
    }
    __aicore__ static inline __cbuf__ float* ReuseB1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>((s & 1) ? 131072ULL : 65536ULL);
    }
    __aicore__ static inline __cbuf__ float* GenA1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>((s & 1) ? 81920ULL : 16384ULL);
    }
    __aicore__ static inline __cbuf__ float* GenB1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>((s & 1) ? 344064ULL : 212992ULL);
    }
    __aicore__ static inline __cbuf__ float* SlimA1()
    {
        return reinterpret_cast<__cbuf__ float*>(0ULL);
    }
    __aicore__ static inline __cbuf__ float* SlimB1(int32_t s)
    {
        return reinterpret_cast<__cbuf__ float*>((s & 1) ? 294912ULL : 262144ULL);
    }
    __aicore__ static inline __ca__ float* L0A(int32_t s)
    {
        return reinterpret_cast<__ca__ float*>((s & 1) ? 32768ULL : 0ULL);
    }
    __aicore__ static inline __cb__ float* L0B(int32_t s)
    {
        return reinterpret_cast<__cb__ float*>((s & 1) ? 32768ULL : 0ULL);
    }
    __aicore__ static inline __cc__ float* L0C(int32_t s)
    {
        return reinterpret_cast<__cc__ float*>((s & 1) ? 65536ULL : 0ULL);
    }
    __aicore__ static inline __ca__ half* DekA0H()
    {
        return reinterpret_cast<__ca__ half*>(0ULL);
    }
    __aicore__ static inline __ca__ half* DekA0L()
    {
        return reinterpret_cast<__ca__ half*>(16384ULL);
    }
    __aicore__ static inline __ca__ half* DekA1H()
    {
        return reinterpret_cast<__ca__ half*>(32768ULL);
    }
    __aicore__ static inline __ca__ half* DekA1L()
    {
        return reinterpret_cast<__ca__ half*>(49152ULL);
    }
    __aicore__ static inline __cb__ half* DekBH(int32_t s)
    {
        return reinterpret_cast<__cb__ half*>((s & 1) ? 32768ULL : 0ULL);
    }
    __aicore__ static inline __cb__ half* DekBL(int32_t s)
    {
        return reinterpret_cast<__cb__ half*>((s & 1) ? 49152ULL : 16384ULL);
    }
    __aicore__ static inline __cbuf__ half* DekL1B(int32_t s)
    {
        return reinterpret_cast<__cbuf__ half*>((s & 1) ? 262144ULL : 0ULL);
    }
    __aicore__ static inline __cbuf__ half* DekL1AHi(int32_t s)
    {
        return reinterpret_cast<__cbuf__ half*>((s & 1) ? 294912ULL : 32768ULL);
    }
    __aicore__ static inline __cbuf__ half* DekL1ALo(int32_t s)
    {
        return reinterpret_cast<__cbuf__ half*>((s & 1) ? 360448ULL : 98304ULL);
    }
};

__aicore__ static inline void IssueNd2NzF32(
    __cbuf__ float* dst, __gm__ float* src,
    int32_t rows, int32_t cols, int32_t srcStride, int32_t dstC0Stride)
{
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        dst, src, 0, 1, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols),
        0, static_cast<uint16_t>(srcStride), static_cast<uint16_t>(dstC0Stride), 1, 0);
}

__aicore__ static inline void LoadCaF32(
    __ca__ float* dst, __cbuf__ float* src, int32_t tm, int32_t ks, bool transpose)
{
    if (!transpose) {
        img2colv2_cbuf_to_ca(
            dst, src, static_cast<uint16_t>(ks), static_cast<uint16_t>(tm),
            0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, static_cast<uint16_t>(ks));
    } else {
        img2colv2_cbuf_to_ca(
            dst, src, static_cast<uint16_t>(tm), static_cast<uint16_t>(ks),
            0, 0, 1, 1, 1, 1, 1, 1, false, false, true, false, static_cast<uint16_t>(tm));
    }
}

__aicore__ static inline void LoadCbF32(
    __cb__ float* dst, __cbuf__ float* src, int32_t ks, int32_t tn, bool transpose)
{
    if (!transpose) {
        img2colv2_cbuf_to_cb(
            dst, src, static_cast<uint16_t>(tn), static_cast<uint16_t>(ks),
            0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, static_cast<uint16_t>(tn));
    } else {
        load_cbuf_to_cb(
            dst, src, 0, static_cast<uint8_t>((ks >> 3) * (tn >> 4)), 1, 0, 0, false, inc);
    }
}

__aicore__ static inline void StoreFixpipeF32(
    __gm__ float* dst, __cc__ float* src, int32_t nCols, int32_t mRows, int32_t dstStride, int32_t srcStride)
{
    copy_matrix_cc_to_gm(
        dst, src, 0, static_cast<uint16_t>(nCols), static_cast<uint16_t>(mRows),
        static_cast<uint32_t>(dstStride), static_cast<uint16_t>(srcStride),
        0, NoQuant, 0, false, true);
}

__aicore__ static inline void DrainDualPipeFlags()
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
}
#endif

}

#endif
