/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_COMMON_H
#define QIJI_KUNIT_CG_COMMON_H

#include <cstdint>
#include <cmath>
#include "kernel_operator.h"

namespace qiji_cg_prod {

constexpr int32_t kRouteS1 = 0;
constexpr int32_t kRouteBn1 = 1;
constexpr int32_t kRouteW1 = 2;
constexpr int32_t kRouteR8 = 3;
constexpr int32_t kRouteVec64 = 4;
constexpr int32_t kRouteC13 = 5;
constexpr int32_t kRouteC14Cube = 6;
constexpr int32_t kRouteC14Fast = 7;
constexpr int32_t kRouteGeneral = 8;

struct CgKernelArgs {
    __gm__ const float* a;
    __gm__ const float* b;
    __gm__ const float* w;
    __gm__ const int32_t* path;
    __gm__ float* out;
    int64_t bn;
    int32_t w1;
    int32_t w2;
    int32_t pCnt;
    int32_t loRows;
    int32_t width;
};

__aicore__ inline uint16_t CeilBlocks32(uint32_t bytes) {
    return static_cast<uint16_t>((bytes + 31u) >> 5);
}

__aicore__ inline int32_t SafeDiv32(int32_t num, int32_t den) {
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ inline int64_t SafeDiv64(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ inline int32_t SafeCeilDiv32(int32_t num, int32_t den) {
    if (den == 0) {
        return 0;
    }
    return (num + den - 1) / den;
}

__aicore__ inline int64_t SafeCeilDiv64(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    return (num + den - 1) / den;
}

__aicore__ inline void CrossSetMte3(uint8_t fid) {
    ffts_cross_core_sync(PIPE_MTE3, static_cast<uint16_t>((static_cast<uint16_t>(fid) << 8) | 0x21u));
}

__aicore__ inline void CrossSetMte2(uint8_t fid) {
    ffts_cross_core_sync(PIPE_MTE2, static_cast<uint16_t>((static_cast<uint16_t>(fid) << 8) | 0x21u));
}

__aicore__ inline void CrossSetFix(uint8_t fid) {
    ffts_cross_core_sync(PIPE_FIX, static_cast<uint16_t>((static_cast<uint16_t>(fid) << 8) | 0x21u));
}

__aicore__ inline void CrossWait(uint8_t fid) {
    wait_flag_dev(fid);
}

__aicore__ inline void AivSyncAll(uint8_t fid) {
    ffts_cross_core_sync(PIPE_MTE3, static_cast<uint16_t>((static_cast<uint16_t>(fid) << 8) | 0x01u));
    wait_flag_dev(fid);
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void SetNormMask(uint64_t hi, uint64_t lo) {
    set_mask_norm();
    set_vector_mask(hi, lo);
}

__aicore__ inline void DecodePathEntry(
    const __ubuf__ uint64_t* up64, int32_t idx, int32_t& wo, uint32_t& oab, int32_t& oo) {
    const uint64_t q0 = up64[idx * 2];
    const uint64_t q1 = up64[idx * 2 + 1];
    wo = 2 * static_cast<int32_t>(q0 & 0xFFFFFFFFULL) + 1;
    oab = static_cast<uint32_t>(q0 >> 32) | static_cast<uint32_t>(q1 & 0xFFFFFFFFULL);
    oo = static_cast<int32_t>(q1 >> 32);
}

__aicore__ inline bool CheckPathOutOfRange(
    uint32_t oab, int32_t oo, int32_t wo, int32_t width, int32_t loRows) {
    if (oab != 0u || oo < 0) {
        return true;
    }
    return (oo + wo > width || wo > loRows);
}

__aicore__ inline bool CheckAllPathsBad(
    __ubuf__ const int32_t* up, int32_t pCnt, int32_t width, int32_t loRows) {
    for (int32_t p = 0; p < pCnt; ++p) {
        const int32_t wo = 2 * up[p * 4 + 0] + 1;
        const int32_t oa = up[p * 4 + 1];
        const int32_t ob = up[p * 4 + 2];
        const int32_t oo = up[p * 4 + 3];
        if (oa != 0 || ob != 0 || oo < 0) {
            return true;
        }
        if (oo + wo > width || wo > loRows) {
            return true;
        }
    }
    return false;
}

__aicore__ inline int32_t CollectPathListForO(
    __ubuf__ const int32_t* up, int32_t pCnt, int32_t o, int16_t* plistP, int8_t* plistMo) {
    int32_t count = 0;
    for (int32_t p = 0; p < pCnt; ++p) {
        const int32_t wo = 2 * up[p * 4 + 0] + 1;
        const int32_t oo = up[p * 4 + 3];
        if (o >= oo && o < oo + wo) {
            plistP[count] = static_cast<int16_t>(p);
            plistMo[count] = static_cast<int8_t>(o - oo);
            ++count;
        }
    }
    return count;
}

__aicore__ inline void InitPerm3Mask(__ubuf__ uint64_t* umP3, bool extended) {
    umP3[0] = 0x9249249249249249ULL;
    umP3[4] = 0x4924924924924924ULL;
    umP3[8] = 0x2492492492492492ULL;
    if (extended) {
        umP3[12] = 0x9249249249249249ULL;
        umP3[16] = 0x4924924924924924ULL;
    }
}

__aicore__ inline void InitOutPackMask(__ubuf__ uint32_t* umOut, int32_t width, int32_t aosW) {
    if (width == aosW) {
        return;
    }
    if (aosW == 8) {
        const uint32_t m8 = (1u << width) - 1u;
        const uint32_t m32 = m8 | (m8 << 8) | (m8 << 16) | (m8 << 24);
        umOut[0] = m32;
        umOut[1] = m32;
    } else {
        const uint32_t m16 = (1u << width) - 1u;
        const uint32_t m32 = m16 | (m16 << 16);
        umOut[0] = m32;
        umOut[1] = m32;
    }
}

__aicore__ inline void SetupTransposeVa(
    __ubuf__ float* vaSrcBase, int32_t srcRowStride, __ubuf__ float* uoAos,
    __ubuf__ float* uScratch, int32_t aosW) {
    uint64_t srcVa[16];
    uint64_t dstVa[16];
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t hiIdx = (aosW == 16) ? (8 + i) : i;
        srcVa[i] = reinterpret_cast<uint64_t>(vaSrcBase + i * srcRowStride);
        srcVa[i + 8] = reinterpret_cast<uint64_t>(vaSrcBase + hiIdx * srcRowStride);
        dstVa[2 * i] = reinterpret_cast<uint64_t>(uoAos + i * aosW);
        dstVa[2 * i + 1] = reinterpret_cast<uint64_t>(
            (aosW == 16) ? (uoAos + i * 16 + 8) : (uScratch + i * 8));
    }
    set_va_reg_sb(VA4, dstVa);
    set_va_reg_sb(VA5, dstVa + 8);
    set_va_reg_sb(VA6, srcVa);
    set_va_reg_sb(VA7, srcVa + 8);
}

__aicore__ inline void Deinterleave3Comp(
    __ubuf__ float* dstSoa, __ubuf__ float* srcRaw, __ubuf__ uint64_t* umP3,
    int32_t compStride, uint16_t repCnt) {
    auto* srcU = reinterpret_cast<__ubuf__ uint32_t*>(srcRaw);
    auto* m0 = reinterpret_cast<__ubuf__ uint32_t*>(umP3 + 0);
    auto* m1 = reinterpret_cast<__ubuf__ uint32_t*>(umP3 + 8);
    auto* m2 = reinterpret_cast<__ubuf__ uint32_t*>(umP3 + 4);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dstSoa), srcU, m0, repCnt, 1, 0, 8, 1);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dstSoa + compStride), srcU, m1, repCnt, 1, 0, 8, 1);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dstSoa + 2 * compStride), srcU, m2, repCnt, 1, 0, 8, 1);
}

__aicore__ inline void LoadPathAbWBlocks(
    const CgKernelArgs& args, __ubuf__ int32_t* up, __ubuf__ float* uaRaw,
    __ubuf__ float* ubRaw, __ubuf__ float* uWRaw, int32_t r0, int32_t rows, int32_t totWF) {
    copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(args.path),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(args.pCnt * 16)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(uaRaw, const_cast<__gm__ float*>(args.a + r0 * args.w1),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(rows * args.w1 * 4)), 0, 0);
    copy_gm_to_ubuf(ubRaw, const_cast<__gm__ float*>(args.b + r0 * args.w2),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(rows * args.w2 * 4)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(uWRaw, const_cast<__gm__ float*>(args.w),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(totWF * 4)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}

__aicore__ inline bool AccumPathsStrided(
    const CgKernelArgs& args, const __ubuf__ uint64_t* up64,
    __ubuf__ float* srcBase, __ubuf__ float* dstBase, int32_t rowElemStride, uint8_t repStride) {
    uint32_t dirty = 0u;
    for (int32_t p = 0; p < args.pCnt; ++p) {
        int32_t wo = 0;
        uint32_t oab = 0u;
        int32_t oo = 0;
        DecodePathEntry(up64, p, wo, oab, oo);
        if (CheckPathOutOfRange(oab, oo, wo, args.width, args.loRows)) {
            return false;
        }
        const uint32_t pm = ((1u << wo) - 1u) << oo;
        if ((dirty & pm) != 0u) {
            pipe_barrier(PIPE_V);
            dirty = 0u;
        }
        vadd(dstBase + oo * rowElemStride, dstBase + oo * rowElemStride,
             srcBase + p * args.loRows * rowElemStride,
             static_cast<uint8_t>(wo), 1, 1, 1, repStride, repStride, repStride);
        dirty |= pm;
    }
    return true;
}

__aicore__ inline void PackAndStoreOutput(
    __gm__ float* outDst, __ubuf__ float* uoAos, __ubuf__ float* uoPack,
    __ubuf__ uint32_t* umOut, int32_t rows, int32_t width, int32_t aosW) {
    __ubuf__ float* storePtr = uoAos;
    if (width != aosW) {
        pipe_barrier(PIPE_V);
        const uint16_t packRep = static_cast<uint16_t>((rows * aosW + 63) >> 6);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(uoPack),
                  reinterpret_cast<__ubuf__ uint32_t*>(uoAos),
                  umOut, packRep, 1, 0, 8, 0);
        storePtr = uoPack;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint32_t outBytes = static_cast<uint32_t>(rows * width * 4);
    if ((outBytes & 31u) == 0u) {
        copy_ubuf_to_gm(outDst, storePtr, 0, 1, static_cast<uint16_t>(outBytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(outDst, storePtr, 0, 1, outBytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void InitPad8GatherOffsets(__ubuf__ uint32_t* up8Off) {
    for (int32_t r = 0; r < 64; ++r) {
        for (int32_t j = 0; j < 7; ++j) {
            up8Off[r * 8 + j] = static_cast<uint32_t>((r * 7 + j) * 4);
        }
        up8Off[r * 8 + 7] = 448u * 4u;
    }
}

__aicore__ inline void InitExp56GatherOffsets(__ubuf__ uint32_t* uexp56) {
    for (int32_t m1 = 0; m1 < 7; ++m1) {
        for (int32_t m2 = 0; m2 < 7; ++m2) {
            uexp56[m1 * 8 + m2] = static_cast<uint32_t>((m1 * 7 + m2) * 4);
        }
        uexp56[m1 * 8 + 7] = 49u * 4u;
    }
    for (int32_t i = 56; i < 64; ++i) {
        uexp56[i] = 49u * 4u;
    }
}

__aicore__ inline void CopyGmToUbAuto(
    __ubuf__ float* dst, __gm__ const float* src, int64_t byteOff, uint32_t nBytes) {
    if ((byteOff & 31LL) == 0LL) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ float*>(src), 0, 1, CeilBlocks32(nBytes), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ float*>(src), 0, 1, nBytes, 0, 0, 0, 0);
    }
}

#endif

}

#endif
