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

namespace NsNeighborListPbc {

inline void LaunchCellFallbackKernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t B, uint32_t N, uint32_t K, float r_cut, uint32_t blockNum, aclrtStream stream);

inline int64_t ComputeDirect64TargetCores(int64_t B64, int64_t N64, int64_t maxAiv)
{
    constexpr int64_t kMinPairsPerCore = 512LL;
    const int64_t totalPairs = B64 * N64 * N64;
    const int64_t minBatchCores = (B64 < maxAiv) ? B64 : maxAiv;
    int64_t targetCores = (totalPairs + kMinPairsPerCore - 1LL) / kMinPairsPerCore;
    if (targetCores < minBatchCores) { targetCores = minBatchCores; }
    const int64_t directCap = (totalPairs < 2097152LL) ? 20LL : maxAiv;
    if (targetCores > directCap) { targetCores = directCap; }
    if (targetCores > maxAiv) { targetCores = maxAiv; }
    return targetCores;
}

inline void ComputeDirect64Dispatch(
    int64_t B64, int64_t N64, float r_cut, int64_t maxAiv,
    int64_t& coresPerBatch, int64_t& workSpan, int64_t& blockNum)
{
    coresPerBatch = 0LL; workSpan = B64; blockNum = 1LL;
    if (N64 <= 1LL || !(r_cut > 0.0f) || maxAiv <= 1LL) { return; }
    const int64_t safeB64 = (B64 > 0LL) ? B64 : 1LL;
    const int64_t targetCores = ComputeDirect64TargetCores(B64, N64, maxAiv);
    if (targetCores > 1LL && targetCores >= B64) {
        int64_t cpb = targetCores / safeB64;
        const int64_t maxCpbByRows = (N64 >= 6LL) ? ((N64 + 5LL) / 6LL) : 1LL;
        if (cpb > maxCpbByRows) { cpb = maxCpbByRows; }
        if (cpb < 1LL) { cpb = 1LL; }
        if (cpb > 255LL) { cpb = 255LL; }
        coresPerBatch = cpb; blockNum = B64 * cpb;
    } else if (targetCores > 1LL) {
        const int64_t safeTarget = (targetCores > 0LL) ? targetCores : 1LL;
        workSpan = (B64 + safeTarget - 1LL) / safeTarget;
        const int64_t safeWorkSpan = (workSpan > 0LL) ? workSpan : 1LL;
        blockNum = (B64 + safeWorkSpan - 1LL) / safeWorkSpan;
    }
}

inline void LaunchDirect64(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    int64_t B64, int64_t N64, int64_t K64, float r_cut, int64_t maxAiv, aclrtStream stream)
{
    int64_t coresPerBatch = 0LL, workSpan = B64, blockNum = 1LL;
    ComputeDirect64Dispatch(B64, N64, r_cut, maxAiv, coresPerBatch, workSpan, blockNum);
    const uint32_t dispatchPack =
        (static_cast<uint32_t>(coresPerBatch) << 24U) | (static_cast<uint32_t>(workSpan) & 0xFFFFFFU);
    const uint64_t packedBNK =
        (static_cast<uint64_t>(static_cast<uint32_t>(B64)) << 32U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(N64)) << 16U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(K64) & 0xFFFFU));
    neighbor_list_direct64_kernel<<<static_cast<uint32_t>(blockNum), nullptr, stream>>>(
        pos, box, idx, dist, num, packedBNK, r_cut, dispatchPack);
}

inline bool TryLaunchDirectSym(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    int64_t B64, int64_t N64, int64_t K64, float r_cut, int64_t capAiv, aclrtStream stream)
{
    if (!(B64 >= 2LL && N64 <= 128LL && K64 <= 64LL && r_cut > 0.0f && capAiv >= B64)) {
        return false;
    }
    const int64_t safeB64 = (B64 > 0LL) ? B64 : 1LL;
    int64_t cpb = capAiv / safeB64;
    if (cpb > 4LL) { cpb = 4LL; }
    if (cpb < 1LL) { return false; }
    const uint32_t Np = (static_cast<uint32_t>(N64) + 7U) & ~7U;
    const uint32_t T = Np >> 3U;
    const uint64_t wsBytes =
        2048ULL + static_cast<uint64_t>(B64) * static_cast<uint64_t>(T) * static_cast<uint64_t>(T) * 256ULL;
    void* symWs = nullptr;
    if (aclrtMalloc(&symWs, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE || symWs == nullptr) {
        return false;
    }
    static uint32_t g_sym_gen = 0x13579BDFU;
    uint32_t gen = (++g_sym_gen) * 0x9E3779B9U;
    if (gen == 0U || gen == 0xFFFFFFFFU) { gen = 0x5A5A5A5AU; }
    const double rcd = static_cast<double>(r_cut);
    const double rc2d = rcd * rcd;
    const float rc2h = static_cast<float>(rc2d);
    const float rc2l = static_cast<float>(rc2d - static_cast<double>(rc2h));
    neighbor_list_direct_sym_kernel<<<static_cast<uint32_t>(B64 * cpb), nullptr, stream>>>(
        pos, box, idx, dist, num, (GM_ADDR)(symWs),
        static_cast<int32_t>(B64), static_cast<int32_t>(N64), static_cast<int32_t>(K64),
        static_cast<int32_t>(cpb), r_cut, rc2h, rc2l, gen);
    aclrtSynchronizeStream(stream);
    aclrtFree(symWs);
    return true;
}

inline void LaunchDirectKernel(GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
                               int64_t B64, int64_t N64, int64_t K64, float r_cut, int64_t maxAiv, aclrtStream stream)
{
    if (N64 <= 64LL) {
        LaunchDirect64(pos, box, idx, dist, num, B64, N64, K64, r_cut, maxAiv, stream);
        return;
    }
    const int64_t totalRows = B64 * N64;
    int64_t capAiv = (totalRows <= 256LL) ? 20LL : 24LL;
    if (maxAiv > 0LL && maxAiv < capAiv) { capAiv = maxAiv; }
    if (capAiv < 1LL) { capAiv = 1LL; }

    // Intercept non-positive and NaN r_cut so negative r_cut never squares to positive rc2_hi.
    if (!(r_cut > 0.0f)) {
        int64_t needBlocks = (totalRows + 63LL) / 64LL;
        if (needBlocks < 1LL) { needBlocks = 1LL; }
        int64_t fbBlk = (needBlocks < capAiv) ? needBlocks : capAiv;
        if (fbBlk < 1LL) { fbBlk = 1LL; }
        LaunchCellFallbackKernel(pos, box, idx, dist, num, static_cast<uint32_t>(B64),
                                 static_cast<uint32_t>(N64), static_cast<uint32_t>(K64),
                                 r_cut, static_cast<uint32_t>(fbBlk), stream);
        return;
    }
    if (TryLaunchDirectSym(pos, box, idx, dist, num, B64, N64, K64, r_cut, capAiv, stream)) {
        return;
    }
    int64_t tileBlk = (totalRows < capAiv) ? totalRows : capAiv;
    if (tileBlk < 1LL) { tileBlk = 1LL; }
    const uint64_t packedNKBlk =
        (static_cast<uint64_t>(static_cast<uint32_t>(N64)) & 0xFFFFULL) |
        ((static_cast<uint64_t>(static_cast<uint32_t>(K64)) & 0xFFFFULL) << 16U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(tileBlk)) << 32U);
    neighbor_list_direct_tile_kernel<<<static_cast<uint32_t>(tileBlk), nullptr, stream>>>(
        pos, box, idx, dist, num, static_cast<uint32_t>(B64), packedNKBlk, r_cut);
}

} // namespace NsNeighborListPbc
