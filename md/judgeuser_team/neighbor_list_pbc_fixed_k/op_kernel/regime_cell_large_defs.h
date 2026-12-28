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

#if !defined(ASCENDC_CPU_DEBUG)
#define NL_CELL_HOT_KERN   __attribute__((minsize, section(".text.cell_hot"), aligned(512)))
#define NL_CELL_HOT_INLINE __attribute__((minsize))
#define NL_CELL_WARM_FN    __attribute__((noinline, minsize, section(".text.cell_hot")))
#else
#define NL_CELL_HOT_KERN   __attribute__((minsize, aligned(512)))
#define NL_CELL_HOT_INLINE __attribute__((minsize))
#define NL_CELL_WARM_FN    __attribute__((noinline, minsize))
#endif

namespace NsNeighborListPbc {
namespace NsCellLarge {

template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(byteOff));
}

// Phase 1A UB Map [512 .. 157696 B]
constexpr uint32_t kP1GrpStride  = 3584U;
constexpr uint32_t kP1A_GrpOut   = 512U;
constexpr uint32_t kP1A_Atom     = 57856U;
constexpr uint32_t kP1A_Cid      = 94720U;
constexpr uint32_t kP1A_Ord      = 107008U;
constexpr uint32_t kP1A_Pos256   = 119296U;
constexpr uint32_t kP1A_OffXYZ   = 122368U;
constexpr uint32_t kP1A_F        = 125440U;
constexpr uint32_t kP1A_Tmp      = 128512U;
constexpr uint32_t kP1A_CoreMeta = 144896U;
constexpr uint32_t kP1A_Pos256B  = 157696U;

// Phase 1B UB Map [512 .. 176128 B]
constexpr uint32_t kP1B_Cap      = 4096U;
constexpr uint32_t kP1B_Out      = 512U;
constexpr uint32_t kP1B_In       = 66048U;
constexpr uint32_t kP1B_MetaAll  = 131584U;
constexpr uint32_t kP1B_LocHist  = 152064U;
constexpr uint32_t kP1B_LocPref  = 154624U;
constexpr uint32_t kP1B_ChunkSum = 157184U;
constexpr uint32_t kP1B_GathOff  = 159744U;

// Phase 2 Hybrid 64-Surv + 32-Hot UB Map [512 .. 187392 B]
constexpr uint32_t kPencilCap    = 2048U;
constexpr uint32_t kSlabCandCap  = 512U;
constexpr uint32_t kCandBufCap   = 512U;
constexpr uint32_t kP2Pen        =    512U;
constexpr uint32_t kP2TailBoth   =    512U;
constexpr uint32_t kP2Cand       =  33280U;
constexpr uint32_t kP2PackJ0     =  41472U;
constexpr uint32_t kP2PackN0     =  46592U;
constexpr uint32_t kP2PackN1     =  47360U;
constexpr uint32_t kP2TailNum    =  49664U;
constexpr uint32_t kP2ColHeads   =  50176U;
constexpr uint32_t kP2NextOff    =  51840U;
constexpr uint32_t kP2BrcbOff0   =   1152U;
constexpr uint32_t kP2BrcbOff1   =   2688U;
constexpr uint32_t kP2BrcbOff2   =   3712U;
constexpr uint32_t kP2PackMeta   =  56704U;
constexpr uint32_t kP2PackD0     =  58752U;
constexpr uint32_t kP2PackJ1     =  63872U;
constexpr uint32_t kP2PackD1     =  68992U;
constexpr uint32_t kP2SurvD2     =  74240U;
constexpr uint32_t kP2SurvJ      =  81408U;
constexpr uint32_t kCoarseXYZF   =  89344U;
constexpr uint32_t kCoarseTmp8F  = 131584U;
constexpr uint32_t kCoarseMaskR  = 156160U;
constexpr uint32_t kSortPropA    =  89344U;
constexpr uint32_t kP2OutIdx     =  94720U;
constexpr uint32_t kP2OutDist    =  97792U;
constexpr uint32_t kP2OrigI      = 100864U;
constexpr uint32_t kP2TmpF0      = 103680U;
constexpr uint32_t kP2TmpF1      = 107008U;
constexpr uint32_t kP2TmpF2      = 110848U;
constexpr uint32_t kP2TmpJ32     = 113664U;
constexpr uint32_t kCoarseMask   = 157696U;
constexpr uint32_t kFD_CMask     = 158464U;
constexpr uint32_t kFD_NearMask  = 158720U;
constexpr uint32_t kFD_TmpMask   = 158976U;
constexpr uint32_t kP2PadBoth    = 159744U;
constexpr uint32_t kP2TailStash  = 160512U;
constexpr uint32_t kP2TailQMeta  = 160512U;
constexpr uint32_t kTailHdrWords = 256U;
constexpr uint32_t kTailStashCap = 6464U;

__aicore__ inline void CopyU2U4Ch_Ptr(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t cntAln8)
{
    const uint16_t blk = static_cast<uint16_t>(cntAln8 >> 3U);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), 0, 4, blk,
                      static_cast<uint16_t>((kPencilCap >> 3U) - blk), static_cast<uint16_t>((512U >> 3U) - blk));
}

__aicore__ inline void InitLinearRamp(const AscendC::LocalTensor<int32_t>& dst, __ubuf__ int32_t* pDst, int32_t step, uint32_t totalLen)
{
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < 8; ++p) pDst[p] = p * step;
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    uint32_t span = 8U;
    #pragma clang loop unroll(disable)
    while (span < totalLen) {
        const uint32_t rem = totalLen - span;
        const uint32_t cur = (rem < span) ? rem : span;
        AscendC::Adds(dst[span], dst, static_cast<int32_t>(span) * step, static_cast<int32_t>(cur));
        AscendC::PipeBarrier<PIPE_V>();
        span <<= 1U;
    }
    AscendC::ResetMask();
}

__aicore__ inline uint32_t MergeSortStepCell(uint32_t srcOff, uint32_t dstOff, uint32_t off, uint32_t len, uint32_t sortN)
{
    const uint32_t step = len << 2U;
    const uint32_t safeStep = (step > 0U) ? step : 1U;
    const uint32_t fullGroups = sortN / safeStep;
    uint32_t rep = 1U, valid = 0U;
    uint64_t src1 = 0ULL;
    if (off == 0U && fullGroups > 0U && len <= 2048U) {
        rep = fullGroups;
        const uint64_t l64 = static_cast<uint64_t>(len);
        src1 = l64 | (l64 << 16U) | (l64 << 32U) | (l64 << 48U);
        valid = 0xFU;
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0U; j < 4U; ++j) {
            const uint32_t curOff = off + j * len;
            if (curOff < sortN) {
                const uint32_t rem = sortN - curOff;
                src1 |= (static_cast<uint64_t>((rem < len) ? rem : len) << (j << 4U));
                valid |= (1U << j);
            }
        }
    }
    __ubuf__ float* pS = UbPtr<float>(srcOff) + (off << 1U);
    __ubuf__ float* pD = UbPtr<float>(dstOff) + (off << 1U);
    if (valid == 1U) {
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pD), reinterpret_cast<__ubuf__ void*>(pS),
                          0, 1, static_cast<uint16_t>((static_cast<uint32_t>(src1 & 0xFFFFULL) << 1U) >> 3U), 0, 0);
    } else {
        __ubuf__ float* aa[4] = { pS, (valid & 2U) ? (pS + (len << 1U)) : pS,
                                  (valid & 4U) ? (pS + (len << 2U)) : pS, (valid & 8U) ? (pS + len * 6U) : pS };
        vmrgsort4(pD, aa, src1, static_cast<uint64_t>(rep) | (static_cast<uint64_t>(valid) << 8U));
    }
    return rep * step;
}

static __aicore__ __attribute__((noinline, minsize)) uint32_t SortRowCell(
    __ubuf__ float* pBaseF, uint32_t keysOff, uint32_t valsOff, uint32_t offA, uint32_t offB, uint32_t sortN)
{
    (void)pBaseF;
    vbitsort(UbPtr<float>(offA), UbPtr<float>(keysOff), UbPtr<uint32_t>(valsOff), static_cast<uint8_t>(sortN >> 5U));
    pipe_barrier(PIPE_V);
    uint32_t srcOff = offA, dstOff = offB;
    #pragma clang loop unroll(disable)
    for (uint32_t len = 32U; len < sortN; len <<= 2U) {
        uint32_t off = 0U;
        #pragma clang loop unroll(disable)
        while (off < sortN) { off += MergeSortStepCell(srcOff, dstOff, off, len, sortN); }
        pipe_barrier(PIPE_V);
        const uint32_t tmpOff = srcOff; srcOff = dstOff; dstOff = tmpOff;
    }
    return srcOff;
}

__aicore__ inline void WaitMte3Slot(bool* mte3Pend, uint32_t slot)
{
    if (!mte3Pend[slot]) return;
    if (slot == 0U) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
    else { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1); }
    mte3Pend[slot] = false;
}

__aicore__ inline void WaitAllMte3(bool* mte3Pend) { WaitMte3Slot(mte3Pend, 0U); WaitMte3Slot(mte3Pend, 1U); }

__aicore__ inline void WaitMte3Bit(uint32_t& st, uint32_t slot)
{
    if ((st & (1U << slot)) == 0U) return;
    if (slot == 0U) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
    else { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1); }
    st &= ~(1U << slot);
}

__aicore__ inline void UnpackSlabMeta(__ubuf__ const uint32_t* pU, __ubuf__ uint32_t* pPackU)
{
    const uint32_t m0 = pU[111], m1 = pU[112];
    pPackU[240U] = m0 & 0x3FU; pPackU[241U] = (m0 >> 6U) & 0x3FU;
    pPackU[242U] = (m0 >> 12U) & 0x3FU; pPackU[243U] = (m0 >> 18U) & 0x3FU;
    pPackU[244U] = m1 & 0x3FU; pPackU[245U] = (m1 >> 6U) & 0x3FU;
    pPackU[246U] = ((m1 >> 12U) & 0xFU) | (((m1 >> 16U) & 0xFU) << 8U);
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc
