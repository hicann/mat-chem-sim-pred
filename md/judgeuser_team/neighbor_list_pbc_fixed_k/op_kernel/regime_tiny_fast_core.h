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

namespace NsTinyFast {

template <bool kIsTiny8, bool kIsK1, bool kCheckZeroEarlyExit, bool kIsDual, bool kKnownK8>
static __aicore__ inline void MicroCoreInitVec(uint32_t packedNK, uint32_t rCnt, uint8_t vReps8)
{
    constexpr float kPosInf = __builtin_inff();
    constexpr uint32_t xyzStride = kIsTiny8 ? 8U : 16U;
    float infC = kPosInf;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbAt<float>(OFF_CONST), infC, 1U, 1U, 1U, 8U, 0U);
    vector_dup(UbAt<int32_t>(OFF_CONST) + 64U, int32_t(-1), 1U, 1U, 1U, 8U, 0U);
    if constexpr (kIsK1) {
        vector_dup(UbAt<int32_t>(OFF_CONST) + 128U, int32_t(1), 1U, 1U, 1U, 8U, 0U);
    } else if constexpr (kIsTiny8) {
        float negInfC = -kPosInf;
        vector_dup(UbAt<float>(OFF_CONST) + 128U, negInfC, 1U, 1U, 1U, 8U, 0U);
    }
    if constexpr (kIsK1 || kIsTiny8 || !kIsDual) vector_dup(UbAt<float>(OFF_ZERO), float(0.0f), vReps8, 1U, 1U, 8U, 0U);
    if constexpr (!kIsK1) {
        const uint8_t sReps8 = kIsTiny8 ? (kIsDual ? uint8_t(2U) : uint8_t(4U)) : (kIsDual ? uint8_t(4U) : static_cast<uint8_t>((rCnt + 1U) >> 1U));
        float negInfF = -kPosInf;
        vector_dup(UbAt<float>(OFF_NEGD2), negInfF, sReps8, 1U, 1U, 8U, 0U);
        vector_dup(UbAt<int32_t>(OFF_NEGIDX), int32_t(-1), sReps8, 1U, 1U, 8U, 0U);
        if constexpr (kCheckZeroEarlyExit || !kKnownK8) {
            const uint32_t K = packedNK & 0xFFFFU;
            if (kCheckZeroEarlyExit || K > xyzStride) {
                const uint8_t outReps8 = static_cast<uint8_t>(((rCnt * K + 63U) & ~63U) >> 6U);
                vector_dup(UbAt<float>(OFF_OUTDIST), infC, outReps8, 1U, 1U, 8U, 0U);
                vector_dup(UbAt<int32_t>(OFF_OUTIDX), int32_t(-1), outReps8, 1U, 1U, 8U, 0U);
                if constexpr (kCheckZeroEarlyExit) vector_dup(UbAt<int32_t>(OFF_OUTNUM), int32_t(0), 1U, 1U, 1U, 8U, 0U);
            }
        }
    }
    vector_dup(UbAt<float>(OFF_XYZ), float(0.0f), 1U, 1U, 1U, 8U, 0U);
}

template <bool kIsTiny8, bool kIsK1, bool kIsDual>
static __aicore__ inline void MicroCoreInitScalarMasks(uint32_t N, uint32_t rStart, uint32_t rCnt)
{
    const uint64_t m3N = (1ULL << (N * 3U)) - 1ULL;
    const uint64_t base3 = kIsTiny8 ? 0x00249249ULL : 0x0000249249249249ULL;
    __ubuf__ uint64_t* pMask3 = UbAt<uint64_t>(OFF_POSOFF);
    pMask3[0] = base3 & m3N; pMask3[4] = (base3 << 1U) & m3N; pMask3[8] = (base3 << 2U) & m3N;
    if constexpr (!kIsK1) {
        uint64_t sq = 0x0000000100000000ULL;
        const uint64_t inc = 0x0000000200000002ULL;
        if constexpr (kIsTiny8) {
            __ubuf__ uint64_t* pSeqSrc = UbAt<uint64_t>(OFF_SEQSMALL + 256U);
            pSeqSrc[0] = sq; sq += inc; pSeqSrc[1] = sq; sq += inc; pSeqSrc[2] = sq; sq += inc; pSeqSrc[3] = sq;
        } else {
            __ubuf__ uint64_t* pSeq64 = UbAt<uint64_t>(OFF_SEQSMALL);
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < 8U; ++k) { pSeq64[k] = sq; sq += inc; }
        }
    }
    const uint32_t validCols = (1U << N) - 1U;
    if constexpr (kIsTiny8) {
        const uint64_t full = (static_cast<uint64_t>(validCols) * 0x0101010101010101ULL) & ~0x8040201008040201ULL;
        UbAt<uint64_t>(OFF_NOSELF)[0] = kIsDual ? ((full >> (rStart << 3U)) & (~0ULL >> ((8U - rCnt) << 3U)))
                                                : (full & (~0ULL >> ((8U - N) << 3U)));
    } else {
        const uint32_t totalSlots = kIsDual ? 8U : ((rCnt + 3U) & ~3U);
        const uint32_t baseR = kIsDual ? rStart : 0U;
        __ubuf__ uint16_t* pNoSelf16 = UbAt<uint16_t>(OFF_NOSELF);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < totalSlots; ++r) {
            pNoSelf16[r] = (r < rCnt) ? static_cast<uint16_t>(validCols & ~(1U << (baseR + r))) : uint16_t(0U);
        }
    }
}

template <bool kIsTiny8, bool kIsK1, bool kIsDual>
static __aicore__ inline void MicroCoreDeinterleaveDiff(uint32_t rStart, uint32_t rCnt, uint8_t vReps8)
{
    constexpr uint32_t axSpan = kIsTiny8 ? 64U : (kIsDual ? 128U : 256U);
    constexpr uint32_t xyzStride = kIsTiny8 ? 8U : 16U;
    constexpr uint8_t rowStrideBlk = kIsTiny8 ? 1U : 2U;
    constexpr uint64_t gatherMask = kIsTiny8 ? 0xFFFFFFULL : 0xFFFFFFFFFFFFULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1); pipe_barrier(PIPE_V);
    if constexpr (kIsK1 || kIsTiny8 || !kIsDual) {
        set_cmpmask(UbAt<float>(OFF_CONST));
        vsel(UbAt<float>(OFF_DIAGINF), UbAt<float>(OFF_ZERO), UbAt<uint8_t>(OFF_NOSELF), vReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    }
    if constexpr (!kIsK1) {
        if constexpr (kIsTiny8) vadds(UbAt<int32_t>(OFF_SEQSMALL), UbAt<int32_t>(OFF_SEQSMALL + 256U), int32_t(0), 1U, 1U, 0U, 8U, 8U);
        else {
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(UbAt<int32_t>(OFF_SEQSMALL) + xyzStride, UbAt<int32_t>(OFF_SEQSMALL), int32_t(0), static_cast<uint8_t>(rCnt - 1U), 1U, 1U, rowStrideBlk, 0U);
        }
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, gatherMask);
    vreducev2(UbAt<uint32_t>(OFF_XYZ), UbAt<uint32_t>(OFF_POSCHUNK), UbAt<uint32_t>(OFF_POSOFF), 1U, 1U, 0U, 8U, 0U);
    vreducev2(UbAt<uint32_t>(OFF_XYZ) + xyzStride, UbAt<uint32_t>(OFF_POSCHUNK), UbAt<uint32_t>(OFF_POSOFF) + 8U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(UbAt<uint32_t>(OFF_XYZ) + 2U * xyzStride, UbAt<uint32_t>(OFF_POSCHUNK), UbAt<uint32_t>(OFF_POSOFF) + 16U, 1U, 1U, 0U, 8U, 0U);
    pipe_barrier(PIPE_V); set_vector_mask(~0ULL, ~0ULL);
    vabs(UbAt<float>(OFF_JLO), UbAt<float>(OFF_XYZ), 1U, 1U, 1U, 8U, 8U);
    vbrcb(UbAt<uint32_t>(OFF_QI), UbAt<uint32_t>(OFF_XYZ), 1U, 8U, kIsTiny8 ? 3U : 6U); pipe_barrier(PIPE_V);
    vcmax(UbAt<float>(OFF_BOXMETA) + 56U, UbAt<float>(OFF_JLO), 1U, 1U, 1U, 8U, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    const uint32_t qiOff = kIsDual ? (rStart * 8U) : 0U;
    if constexpr (kIsTiny8) {
        vsub(UbAt<float>(OFF_DHI), UbAt<float>(OFF_QI) + qiOff, UbAt<float>(OFF_XYZ), 3U, 1U, 1U, 0U, 8U, 8U, 1U);
        pipe_barrier(PIPE_V);
    } else {
        set_vector_mask(0ULL, 0xFFFFULL);
        vsub(UbAt<float>(OFF_DHI), UbAt<float>(OFF_QI) + qiOff, UbAt<float>(OFF_XYZ), static_cast<uint8_t>(rCnt), 1U, 0U, 1U, 2U, 1U, 0U);
        vsub(UbAt<float>(OFF_DHI) + axSpan, UbAt<float>(OFF_QI) + 128U + qiOff, UbAt<float>(OFF_XYZ) + 16U, static_cast<uint8_t>(rCnt), 1U, 0U, 1U, 2U, 1U, 0U);
        vsub(UbAt<float>(OFF_DHI) + 2U * axSpan, UbAt<float>(OFF_QI) + 256U + qiOff, UbAt<float>(OFF_XYZ) + 32U, static_cast<uint8_t>(rCnt), 1U, 0U, 1U, 2U, 1U, 0U);
        pipe_barrier(PIPE_V); set_vector_mask(~0ULL, ~0ULL);
    }
}

template <bool kIsTiny8, bool kIsDual>
static __aicore__ inline bool MicroCoreApplyMicInlineTri(uint32_t rStart, uint32_t rCnt, uint8_t vReps8)
{
    constexpr uint32_t axSpan = kIsTiny8 ? 64U : (kIsDual ? 128U : 256U);
    __ubuf__ float* pM = UbAt<float>(OFF_BOXMETA);
    const bool isOrtho = ComputeBoxInvToMeta(pM, pM);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    const float maxFrac = pM[56] * pM[49];
    if (__builtin_expect(maxFrac >= 4096.0f, 0)) return false;
    if (__builtin_expect(maxFrac >= 16.0f, 0)) WrapSingleBatchVec<kIsTiny8, true, true>(rStart, rCnt, isOrtho, maxFrac);
    if (__builtin_expect(isOrtho, 1)) {
        float i0F = pM[40], i4F = pM[44], i8F = pM[48], nb0 = -pM[0], nb4 = -pM[4], nb8 = -pM[8];
        vmuls(UbAt<float>(OFF_DLO), UbAt<float>(OFF_DHI), i0F, vReps8, 1U, 1U, 8U, 8U);
        vmuls(UbAt<float>(OFF_DLO) + axSpan, UbAt<float>(OFF_DHI) + axSpan, i4F, vReps8, 1U, 1U, 8U, 8U);
        vmuls(UbAt<float>(OFF_DLO) + 2U * axSpan, UbAt<float>(OFF_DHI) + 2U * axSpan, i8F, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vconv_f322f32r(UbAt<float>(OFF_JLO), UbAt<float>(OFF_DLO), 3U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vaxpy(UbAt<float>(OFF_DHI), UbAt<float>(OFF_JLO), nb0, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(UbAt<float>(OFF_DHI) + axSpan, UbAt<float>(OFF_JLO) + axSpan, nb4, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(UbAt<float>(OFF_DHI) + 2U * axSpan, UbAt<float>(OFF_JLO) + 2U * axSpan, nb8, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    } else ApplyTriMic<kIsTiny8>(vReps8);
    return true;
}

template <bool kIsTiny8, bool kInlineTri, bool kIsDual>
static __aicore__ inline bool MicroCoreApplyMic(uint32_t rStart, uint32_t rCnt, uint8_t vReps8)
{
    constexpr uint32_t axSpan = kIsTiny8 ? 64U : (kIsDual ? 128U : 256U);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if constexpr (kInlineTri) return MicroCoreApplyMicInlineTri<kIsTiny8, kIsDual>(rStart, rCnt, vReps8);
    __ubuf__ const uint32_t* pMetaU = UbAt<uint32_t>(OFF_BOXMETA);
    if (__builtin_expect(((pMetaU[1] | pMetaU[2] | pMetaU[3] | pMetaU[5] | pMetaU[6] | pMetaU[7]) & 0x7FFFFFFFU) != 0U, 0)) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3); return false;
    }
    __ubuf__ const float* pMF = UbAt<float>(OFF_BOXMETA);
    float rB0 = pMF[0], rB4 = pMF[4], rB8 = pMF[8];
    float rI0 = 1.0f / rB0, rI4 = (rB4 == rB0) ? rI0 : (1.0f / rB4), rI8 = (rB8 == rB0) ? rI0 : (1.0f / rB8);
    vmuls(UbAt<float>(OFF_DLO), UbAt<float>(OFF_DHI), rI0, vReps8, 1U, 1U, 8U, 8U);
    vmuls(UbAt<float>(OFF_DLO) + axSpan, UbAt<float>(OFF_DHI) + axSpan, rI4, vReps8, 1U, 1U, 8U, 8U);
    vmuls(UbAt<float>(OFF_DLO) + 2U * axSpan, UbAt<float>(OFF_DHI) + 2U * axSpan, rI8, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    if constexpr (kIsTiny8 || kIsDual) vconv_f322f32r(UbAt<float>(OFF_JLO), UbAt<float>(OFF_DLO), kIsTiny8 ? 3U : 6U, 1U, 1U, 8U, 8U);
    else {
        vconv_f322f32r(UbAt<float>(OFF_JLO), UbAt<float>(OFF_DLO), vReps8, 1U, 1U, 8U, 8U);
        vconv_f322f32r(UbAt<float>(OFF_JLO) + axSpan, UbAt<float>(OFF_DLO) + axSpan, vReps8, 1U, 1U, 8U, 8U);
        vconv_f322f32r(UbAt<float>(OFF_JLO) + 2U * axSpan, UbAt<float>(OFF_DLO) + 2U * axSpan, vReps8, 1U, 1U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    float mi = AbsF32(rI0), v4 = AbsF32(rI4), v8 = AbsF32(rI8);
    if (v4 > mi) mi = v4;
    if (v8 > mi) mi = v8;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if (__builtin_expect((pMF[56] * mi) >= 16.0f, 0)) return false;
    float nb0 = -rB0, nb4 = -rB4, nb8 = -rB8;
    vaxpy(UbAt<float>(OFF_DHI), UbAt<float>(OFF_JLO), nb0, vReps8, 1U, 1U, 8U, 8U);
    vaxpy(UbAt<float>(OFF_DHI) + axSpan, UbAt<float>(OFF_JLO) + axSpan, nb4, vReps8, 1U, 1U, 8U, 8U);
    vaxpy(UbAt<float>(OFF_DHI) + 2U * axSpan, UbAt<float>(OFF_JLO) + 2U * axSpan, nb8, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    return true;
}

template <bool kIsTiny8, bool kIsK1, bool kInlineTri, bool kCheckZeroEarlyExit, bool kSingleBatch, bool kIsDual, int kIcp, bool kKnownK8 = false>
static __aicore__ inline void RunMicroCoreFast(
    GM_ADDR posAddr, GM_ADDR boxAddr, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t packedNK, float rCut)
{
    const uint32_t N = packedNK >> 16U;
    const uint32_t b0 = kSingleBatch ? 0U : static_cast<uint32_t>(get_block_idx());
    copy_gm_to_ubuf_align_b32(UbAt<float>(OFF_POSCHUNK), reinterpret_cast<__gm__ float*>(posAddr) + (kSingleBatch ? 0U : b0 * N * 3U), 0, 1, N * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf_align_b32(UbAt<float>(OFF_BOXMETA), reinterpret_cast<__gm__ float*>(boxAddr) + (kSingleBatch ? 0U : b0 * 9U), 0, 1, 36U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if constexpr (kIcp > 0) AscendC::ICachePreLoad(int64_t(kIcp));
    set_mask_norm();
    uint32_t rStart = 0U, rCnt = N;
    if constexpr (kIsDual) {
        const uint32_t subId = static_cast<uint32_t>(get_subblockid()), rHalf = (N + 1U) >> 1U;
        rStart = rHalf & (0U - subId); rCnt = rHalf - (subId & N);
    }
    const uint8_t vReps8 = kIsTiny8 ? uint8_t(1U) : (kIsDual ? uint8_t(2U) : static_cast<uint8_t>((rCnt + 3U) >> 2U));
    MicroCoreInitVec<kIsTiny8, kIsK1, kCheckZeroEarlyExit, kIsDual, kKnownK8>(packedNK, rCnt, vReps8);
    MicroCoreInitScalarMasks<kIsTiny8, kIsK1, kIsDual>(N, rStart, rCnt);
    MicroCoreDeinterleaveDiff<kIsTiny8, kIsK1, kIsDual>(rStart, rCnt, vReps8);
    const uint32_t pNK = kKnownK8 ? ((N << 16U) | 8U) : packedNK;
    if (__builtin_expect(!MicroCoreApplyMic<kIsTiny8, kInlineTri, kIsDual>(rStart, rCnt, vReps8), 0)) {
        RunColdPathAndFinish<kIsTiny8, kIsK1>(idxAddr, distAddr, numAddr, pNK, rCut, PackSlice(b0, rStart, rCnt, kIsDual));
        return;
    }
    FinishLeafRows<kIsTiny8, kIsK1, kCheckZeroEarlyExit, kIsDual ? 1 : 0, kKnownK8>(idxAddr, distAddr, numAddr, pNK, rCut, b0, rStart, rCnt);
}

#if defined(__DAV_C220_CUBE__)
static __aicore__ inline void RunEmpty1x1Frac1Aic(GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t K)
{
    __cbuf__ uint32_t* cBias = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    __ca__ uint32_t* l0a0 = reinterpret_cast<__ca__ uint32_t*>(0U);
    __cb__ uint32_t* l0b0 = reinterpret_cast<__cb__ uint32_t*>(0U);
    __cc__ int32_t* l0c = reinterpret_cast<__cc__ int32_t*>(0U);
    create_cbuf_matrix(cBias, (2LL << 16) | 1LL, uint32_t(0x00000000U));
    create_cbuf_matrix(cBias + 16U, (2LL << 16) | 1LL, uint32_t(0xFFFFFFFFU));
    create_cbuf_matrix(cBias + 32U, (2LL << 16) | 1LL, uint32_t(0x7F800000U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    create_ca_matrix(l0a0, (1LL << 16) | 1LL, uint32_t(0U));
    create_cb_matrix(l0b0, (3LL << 16) | 1LL, uint32_t(0U));
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    copy_cbuf_to_bt(0ULL, cBias, 0U, 1U, 3U, 0U, 0U);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, reinterpret_cast<__ca__ int8_t*>(l0a0), reinterpret_cast<__cb__ int8_t*>(l0b0), 1, 1, 48, 0, 0, 1, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0); set_nd_para(1ULL); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(numAddr), l0c, 0, 1, 1, 1, 16, 0, NoQuant, 0, false, true);
    const uint16_t k16 = static_cast<uint16_t>(K);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(idxAddr), l0c + 256U, 0, k16, 1, K, 16, 0, NoQuant, 0, false, true);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(distAddr), l0c + 512U, 0, k16, 1, K, 16, 0, NoQuant, 0, false, true);
}

template <uint32_t kMaxFrac>
static __aicore__ inline void RunEmpty1x1FracNAic(GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t K)
{
    constexpr int64_t kBiasCfg = (static_cast<int64_t>(kMaxFrac << 1U) << 16) | 1LL;
    constexpr int64_t kL0bCfg = (static_cast<int64_t>(kMaxFrac) << 16) | 1LL;
    constexpr uint16_t kNCols = static_cast<uint16_t>(kMaxFrac << 4U);
    __cbuf__ uint32_t* cBias = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    __ca__ uint32_t* l0a0 = reinterpret_cast<__ca__ uint32_t*>(0U), *l0a1 = reinterpret_cast<__ca__ uint32_t*>(512U);
    __cb__ uint32_t* l0b0 = reinterpret_cast<__cb__ uint32_t*>(0U), *l0bM1 = reinterpret_cast<__cb__ uint32_t*>(8192U);
    __cc__ int32_t* l0cNum = reinterpret_cast<__cc__ int32_t*>(0U), *l0cIdx = reinterpret_cast<__cc__ int32_t*>(16384U);
    __cc__ int32_t* l0cDist = reinterpret_cast<__cc__ int32_t*>(32768U);
    create_cbuf_matrix(cBias, kBiasCfg, uint32_t(0x7F800000U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    create_ca_matrix(l0a0, (1LL << 16) | 1LL, uint32_t(0U));
    create_ca_matrix(l0a1, (1LL << 16) | 1LL, uint32_t(0x01010101U));
    create_cb_matrix(l0b0, kL0bCfg, uint32_t(0U));
    create_cb_matrix(l0bM1, kL0bCfg, uint32_t(0xFFFFFFFFU));
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    copy_cbuf_to_bt(0ULL, cBias, 0U, 1U, static_cast<uint16_t>(kMaxFrac), 0U, 0U);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0cNum, reinterpret_cast<__ca__ int8_t*>(l0a0), reinterpret_cast<__cb__ int8_t*>(l0b0), 1, 1, 16, 0, 0, 0, 1);
    mad(l0cDist, reinterpret_cast<__ca__ int8_t*>(l0a0), reinterpret_cast<__cb__ int8_t*>(l0b0), 1, 1, kNCols, 0, 0, 1, 0);
    mad(l0cIdx, reinterpret_cast<__ca__ int8_t*>(l0a1), reinterpret_cast<__cb__ int8_t*>(l0bM1), 1, 1, kNCols, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0); set_nd_para(1ULL); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(numAddr), l0cNum, 0, 1, 1, 1, 16, 0, NoQuant, 0, false, true);
    const uint16_t k16 = static_cast<uint16_t>(K);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(idxAddr), l0cIdx, 0, k16, 1, K, 16, 0, NoQuant, 0, false, true);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int32_t*>(distAddr), l0cDist, 0, k16, 1, K, 16, 0, NoQuant, 0, false, true);
}
#endif

template <uint32_t kMaxFrac>
static __aicore__ inline void RunEmpty1x1FixpipeAic(GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t K)
{
#if defined(__DAV_C220_CUBE__)
    if constexpr (kMaxFrac == 1U) RunEmpty1x1Frac1Aic(idxAddr, distAddr, numAddr, K);
    else RunEmpty1x1FracNAic<kMaxFrac>(idxAddr, distAddr, numAddr, K);
#else
    (void)idxAddr; (void)distAddr; (void)numAddr; (void)K;
#endif
}

} // namespace NsTinyFast
