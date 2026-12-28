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

namespace neighbor_v5 {

static __aicore__ __attribute__((always_inline)) inline void SingleAtomFastSmall(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm, int32_t K)
{
    if (GetBlockIdx() != 0) return;
    __ubuf__ int32_t* pI = UbI32(0x0000u);
    __ubuf__ float* pD = UbF32(0x0040u);
    __ubuf__ int32_t* pN = UbI32(0x0080u);
    float pinf = PosInfF();
    for (int32_t k = 0; k < K; ++k) { pI[k] = -1; pD[k] = pinf; }
    pN[0] = 0;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    uint32_t rowBytes = static_cast<uint32_t>(K) * 4u;
    bool aligned32 = (((reinterpret_cast<uint64_t>(idxGm) | reinterpret_cast<uint64_t>(distGm)) & 31ULL) == 0ULL) &&
                     ((rowBytes & 31u) == 0u);
    if (aligned32) {
        uint16_t blk = static_cast<uint16_t>(rowBytes >> 5);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(idxGm), reinterpret_cast<__ubuf__ void*>(0x0000u), 0, 1, blk, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(distGm), reinterpret_cast<__ubuf__ void*>(0x0040u), 0, 1, blk, 0, 0);
    } else {
        CopyUbToGmBytes(idxGm, 0LL, 0x0000u, rowBytes);
        CopyUbToGmBytes(distGm, 0LL, 0x0040u, rowBytes);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numGm), UbI32(0x0080u),
                              0, 1, 4u, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
    PipeBarrier<PIPE_ALL>();
}

static __aicore__ __attribute__((always_inline)) inline void SingleAtomStoreChunked(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b0, int32_t cnt, int32_t K, int32_t totalSlots)
{
    constexpr uint32_t UB_NEG1 = 0x0000u;
    constexpr uint32_t UB_INF = 0x1000u;
    constexpr uint32_t UB_ZERO = 0x2000u;
    int32_t doneS = 0;
    while (doneS < totalSlots) {
        int32_t chunk = totalSlots - doneS;
        if (chunk > 1024) chunk = 1024;
        int64_t byteOff = (static_cast<int64_t>(b0) * K + doneS) * 4LL;
        CopyUbToGmBytes(idxGm, byteOff, UB_NEG1, static_cast<uint32_t>(chunk) * 4u);
        CopyUbToGmBytes(distGm, byteOff, UB_INF, static_cast<uint32_t>(chunk) * 4u);
        doneS += chunk;
    }
    int32_t doneN = 0;
    while (doneN < cnt) {
        int32_t chunk = cnt - doneN;
        if (chunk > 1024) chunk = 1024;
        int64_t byteOff = static_cast<int64_t>(b0 + doneN) * 4LL;
        CopyUbToGmBytes(numGm, byteOff, UB_ZERO, static_cast<uint32_t>(chunk) * 4u);
        doneN += chunk;
    }
}

__aicore__ inline void neighbor_single_atom_kernel_impl(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t K)
{
    set_atomic_none();
    if (B == 1 && K <= 16) {
        SingleAtomFastSmall(idxGm, distGm, numGm, K);
        return;
    }
    int32_t cid = GetBlockIdx();
    int32_t cores = GetBlockNum();
    const int32_t safeCores = (cores > 0) ? cores : 1;
    int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(cid) * B) / safeCores);
    int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(cid + 1) * B) / safeCores);
    int32_t cnt = b1 - b0;
    if (cnt <= 0) return;
    constexpr uint32_t UB_NEG1 = 0x0000u;
    constexpr uint32_t UB_INF = 0x1000u;
    constexpr uint32_t UB_ZERO = 0x2000u;
    int32_t totalSlots = cnt * K;
    int32_t fillSlots = totalSlots < 1024 ? totalSlots : 1024;
    uint8_t repsS = static_cast<uint8_t>((fillSlots + 63) >> 6);
    int32_t fillNums = cnt < 1024 ? cnt : 1024;
    uint8_t repsN = static_cast<uint8_t>((fillNums + 63) >> 6);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(UB_NEG1), -1, repsS, 1, 1, 8, 8);
    vector_dup(UbF32(UB_INF), PosInfF(), repsS, 1, 1, 8, 8);
    vector_dup(UbI32(UB_ZERO), 0, repsN, 1, 1, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (totalSlots <= 1024 && cnt <= 1024) {
        int64_t slotByteOff = static_cast<int64_t>(b0) * K * 4LL;
        CopyUbToGmBytes(idxGm, slotByteOff, UB_NEG1, static_cast<uint32_t>(totalSlots) * 4u);
        CopyUbToGmBytes(distGm, slotByteOff, UB_INF, static_cast<uint32_t>(totalSlots) * 4u);
        CopyUbToGmBytes(numGm, static_cast<int64_t>(b0) * 4LL, UB_ZERO, static_cast<uint32_t>(cnt) * 4u);
    } else {
        SingleAtomStoreChunked(idxGm, distGm, numGm, b0, cnt, K, totalSlots);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace neighbor_v5
