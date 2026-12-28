/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
// Included inside namespace NsNeighborListPbc::NsDirect

static __aicore__ inline void SortPackedRows16(
    __ubuf__ uint8_t* pUB, __ubuf__ float* pKeysF, __ubuf__ uint32_t* pValsU,
    __ubuf__ float* pOutKeysF, __ubuf__ int32_t* pOutValsI, uint32_t nRows, bool negateOutKeys)
{
    constexpr float kPosInf = __builtin_inff();
    __ubuf__ float* pPropAF = DUbAt<float>(pUB, kOffRepPropA);
    __ubuf__ float* pSortD = DUbAt<float>(pUB, kOffRepS16D);
    __ubuf__ int32_t* pSortI = DUbAt<int32_t>(pUB, kOffRepS16I);
    const uint8_t sReps8 = static_cast<uint8_t>((nRows + 1U) >> 1U);
    float negInfF = -kPosInf, negOneF = -1.0f;
    vector_dup(pSortD, negInfF, sReps8, 1U, 1U, 8U, 0U);
    vector_dup(pSortI, int32_t(-1), sReps8, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSortD), reinterpret_cast<__ubuf__ void*>(pKeysF),
                      0, static_cast<uint16_t>(nRows), 2U, 0U, 2U);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pSortI), reinterpret_cast<__ubuf__ void*>(pValsU),
                      0, static_cast<uint16_t>(nRows), 2U, 0U, 2U);
    pipe_barrier(PIPE_V);
    vbitsort(pPropAF, pSortD, reinterpret_cast<__ubuf__ uint32_t*>(pSortI), static_cast<uint8_t>(nRows));
    pipe_barrier(PIPE_V);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pSortD), reinterpret_cast<__ubuf__ uint32_t*>(pPropAF),
              reinterpret_cast<__ubuf__ uint32_t*>(pPropAF), static_cast<uint8_t>(nRows), 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pSortI), reinterpret_cast<__ubuf__ uint32_t*>(pPropAF),
              reinterpret_cast<__ubuf__ uint32_t*>(pPropAF), static_cast<uint8_t>(nRows), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    if (negateOutKeys) {
        vmuls(pSortD, pSortD, negOneF, sReps8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pOutKeysF), reinterpret_cast<__ubuf__ void*>(pSortD),
                      0, static_cast<uint16_t>(nRows), 2U, 2U, 0U);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pOutValsI), reinterpret_cast<__ubuf__ void*>(pSortI),
                      0, static_cast<uint16_t>(nRows), 2U, 2U, 0U);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void MergeSort64Rows(__ubuf__ float* pA, __ubuf__ float* pB, uint32_t nRows)
{
    constexpr uint64_t kSrc1_32x2 = 32ULL | (32ULL << 16U);
    constexpr uint64_t kCfg_2way1 = 1ULL | (0x3ULL << 8U);
    uint32_t r = 0U;
    #pragma clang loop unroll(disable)
    for (; r + 4U <= nRows; r += 4U, pA += 512U, pB += 512U) {
        __ubuf__ float* a0[4] = { pA, pA + 64U, pA, pA };
        vmrgsort4(pB, a0, kSrc1_32x2, kCfg_2way1);
        __ubuf__ float* a1[4] = { pA + 128U, pA + 192U, pA + 128U, pA + 128U };
        vmrgsort4(pB + 128U, a1, kSrc1_32x2, kCfg_2way1);
        __ubuf__ float* a2[4] = { pA + 256U, pA + 320U, pA + 256U, pA + 256U };
        vmrgsort4(pB + 256U, a2, kSrc1_32x2, kCfg_2way1);
        __ubuf__ float* a3[4] = { pA + 384U, pA + 448U, pA + 384U, pA + 384U };
        vmrgsort4(pB + 384U, a3, kSrc1_32x2, kCfg_2way1);
    }
    #pragma clang loop unroll(disable)
    for (; r < nRows; ++r, pA += 128U, pB += 128U) {
        __ubuf__ float* aa[4] = { pA, pA + 64U, pA, pA };
        vmrgsort4(pB, aa, kSrc1_32x2, kCfg_2way1);
    }
    pipe_barrier(PIPE_V);
}

// Pure-vector row sorter inside [91648..139264) (noinline -> shrinks direct128/256 .text by ~1.5 KiB!)
static __aicore__ __attribute__((noinline, aligned(64))) void SortPackedRowsVec(
    __ubuf__ float* pKeysF, __ubuf__ uint32_t* pValsU, __ubuf__ float* pOutKeysF,
    __ubuf__ int32_t* pOutValsI, uint32_t nRows, uint32_t effW, bool negateOutKeys)
{
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    set_vector_mask(~0ULL, ~0ULL);
    if (effW == 16U) {
        SortPackedRows16(pUB, pKeysF, pValsU, pOutKeysF, pOutValsI, nRows, negateOutKeys);
        return;
    }
    __ubuf__ float* pPropAF = DUbAt<float>(pUB, kOffRepPropA);
    __ubuf__ float* pPropBF = DUbAt<float>(pUB, kOffRepPropB);
    const uint32_t totLanes = nRows * effW;
    const uint32_t blk32 = totLanes >> 5U;
    const uint8_t totReps8 = static_cast<uint8_t>((totLanes + 63U) >> 6U);
    vbitsort(pPropAF, pKeysF, pValsU, static_cast<uint8_t>(blk32));
    pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* pFinProp = reinterpret_cast<__ubuf__ uint32_t*>(pPropAF);
    if (effW == 64U) {
        MergeSort64Rows(pPropAF, pPropBF, nRows);
        pFinProp = reinterpret_cast<__ubuf__ uint32_t*>(pPropBF);
    }
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pOutKeysF), pFinProp, pFinProp, static_cast<uint8_t>(blk32), 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pOutValsI), pFinProp, pFinProp, static_cast<uint8_t>(blk32), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    if (negateOutKeys) {
        float negOneF = -1.0f;
        vmuls(pOutKeysF, pOutKeysF, negOneF, totReps8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}
