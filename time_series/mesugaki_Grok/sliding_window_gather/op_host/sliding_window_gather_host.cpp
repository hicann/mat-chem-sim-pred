/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_host.h"

#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_sliding_noop_kernel(uint32_t blockDim, aclrtStream stream);
uint32_t aclrtlaunch_sliding_micro_contig_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t totalPts, uint32_t outBytes);
uint32_t aclrtlaunch_sliding_micro_gather_c1_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t cfg);
uint32_t aclrtlaunch_sliding_micro_gather_c2w4_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t cfg);
uint32_t aclrtlaunch_sliding_micro_gather_gen_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C);
uint32_t aclrtlaunch_sliding_tiny_vcopy_w8_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t cfg);
uint32_t aclrtlaunch_sliding_tiny_vcopy_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t cfg);
uint32_t aclrtlaunch_sliding_contig_uniform_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t corePts, uint32_t C);
uint32_t aclrtlaunch_sliding_contig_oneshot_a32_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t cfg);
uint32_t aclrtlaunch_sliding_contig_oneshot_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t totalPts, uint32_t C, uint32_t unitPts, uint32_t uBase, uint32_t uRem, uint32_t aligned32);
uint32_t aclrtlaunch_sliding_contig_stream_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t totalPts, uint32_t C, uint32_t unitPts, uint32_t uBase, uint32_t uRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_d1_batch_reuse_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_d1_vcopy_oneshot_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t cfg);
uint32_t aclrtlaunch_sliding_d1_vcopy_coal64_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_d1_ring_q2_stream_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_d1_ring_q2_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_d1_ring_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_d2_reuse_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t K, uint32_t pBase, uint32_t pRem, uint32_t cacheMode);
uint32_t aclrtlaunch_sliding_ub_vgather_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C, uint32_t K, uint32_t pBase, uint32_t pRem, float invW, float invC);
uint32_t aclrtlaunch_sliding_chunked_general_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out, void* index, uint64_t packWS, uint64_t packDC, uint32_t P, uint32_t chunkPts, uint32_t pieces, uint32_t tBase, uint32_t tRem, float invC);
}

namespace {

struct SwgDispatchCtx {
    void* x;
    void* out;
    void* index;
    aclrtStream stream;
    int64_t N;
    int64_t C;
    int64_t win;
    int64_t stride;
    int64_t dilation;
    int64_t availCores;
    int64_t P;
    int64_t eP;
    int64_t eW;
    int64_t eS;
    int64_t eD;
    int64_t totalPts;
    int64_t outBytes;
    int64_t totBytes;
    int64_t fullSpan;
    uint32_t cacheMode;
    bool allAligned32;
};

inline int32_t SwgToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline int64_t SwgClampMin(int64_t val, int64_t lo)
{
    return (val < lo) ? lo : val;
}

inline int64_t SwgClampMax(int64_t val, int64_t hi)
{
    return (val > hi) ? hi : val;
}

inline void SwgSplitWork(uint32_t total, uint32_t blocks, uint32_t& base, uint32_t& rem)
{
    if (blocks == 0u) {
        base = total;
        rem = 0u;
        return;
    }
    base = total / blocks;
    rem = total - base * blocks;
}

inline int64_t SwgQueryL2CacheBytes()
{
    static int64_t swgL2Cache = 0;
    if (swgL2Cache <= 0) {
        int32_t devId = 0;
        int64_t l2Attr = 0;
        const bool queried =
            (aclrtGetDevice(&devId) == ACL_SUCCESS) &&
            (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_L2_CACHE_SIZE, &l2Attr) == ACL_SUCCESS) &&
            (l2Attr > 0);
        swgL2Cache = queried ? l2Attr : 100663296LL;
    }
    return swgL2Cache;
}

inline uint32_t SwgSnapCoreDivisor(int64_t desired, int64_t limit, int64_t availCores)
{
    if (limit <= 1 || availCores <= 1) {
        return 1u;
    }
    desired = SwgClampMax(SwgClampMin(desired, 1LL), limit);
    if (desired == availCores) {
        return static_cast<uint32_t>(availCores);
    }
    int64_t bestUp = -1;
    int64_t bestDown = 1;
    for (int64_t d = 1; d <= limit; ++d) {
        if ((availCores % d) != 0) {
            continue;
        }
        if (d <= desired) {
            bestDown = d;
        }
        if (d >= desired && bestUp < 0) {
            bestUp = d;
        }
    }
    if (bestUp > 0 && (bestUp - desired) <= (desired - bestDown)) {
        return static_cast<uint32_t>(bestUp);
    }
    return static_cast<uint32_t>(bestDown);
}

inline uint32_t SwgSelectCoreCount(int64_t limit, int64_t totBytes, int64_t availCores, int64_t bytesPerCore)
{
    if (totBytes >= (24LL << 20)) {
        return SwgSnapCoreDivisor(limit, limit, availCores);
    }
    const int64_t safeBpc = (bytesPerCore > 0) ? bytesPerCore : 1;
    const int64_t desired = (totBytes + safeBpc - 1LL) / safeBpc;
    uint32_t cores = SwgSnapCoreDivisor(desired, limit, availCores);
    if (cores == 8u && totBytes < 262144LL) {
        cores = SwgSnapCoreDivisor(7LL, 7LL, availCores);
    }
    return cores;
}

inline uint32_t SwgPickWindowCores(int64_t P, int64_t W, int64_t C, int64_t availCores)
{
    if (P <= 1 || W <= 0 || C <= 0 || availCores <= 1) {
        return 1u;
    }
    const int64_t idxBytes = P * W * 4LL;
    const int64_t totBytes = P * W * C * 4LL + idxBytes;
    if (totBytes <= 8192LL) {
        return 1u;
    }
    const int64_t singleWave = SwgClampMin(availCores / 2, 1LL);
    const int64_t maxCores = (totBytes >= (24LL << 20)) ? availCores : singleWave;
    const int64_t winOutBytes = W * C * 4LL;
    const int64_t winIdxBytes = W * 4LL;
    const int64_t minWinOut = (512LL + winOutBytes - 1LL) / winOutBytes;
    const int64_t minWinIdx = (idxBytes >= 1024LL) ? ((512LL + winIdxBytes - 1LL) / winIdxBytes) : 1LL;
    const int64_t minWinRaw = SwgClampMin((minWinOut > minWinIdx) ? minWinOut : minWinIdx, 1LL);
    const int64_t minWin = (minWinRaw > 0) ? minWinRaw : 1;
    const int64_t limit = SwgClampMax(SwgClampMax(SwgClampMin(P / minWin, 1LL), maxCores), P);
    return SwgSelectCoreCount(limit, totBytes, availCores, 24576LL);
}

inline uint32_t SwgPickTaskCores(int64_t tasks, int64_t totBytes, int64_t availCores)
{
    if (tasks <= 1 || totBytes <= 8192LL || availCores <= 1) {
        return 1u;
    }
    const int64_t singleWave = SwgClampMin(availCores / 2, 1LL);
    const int64_t maxCores = (totBytes >= (24LL << 20)) ? availCores : singleWave;
    const int64_t byBytes = SwgClampMin(totBytes / 1024LL, 1LL);
    const int64_t limit = SwgClampMin(SwgClampMax(SwgClampMax(tasks, maxCores), byBytes), 1LL);
    return SwgSelectCoreCount(limit, totBytes, availCores, 32768LL);
}

inline bool SwgValidateDimensions(int64_t N, int64_t C, int64_t win, int64_t stride, int64_t dilation)
{
    const int64_t maxDil = (win < 64) ? win : 64;
    if (N < 0 || N > (1LL << 24) || C < 1 || C > 256 || (N * C) > (1LL << 28)) {
        return false;
    }
    if (win < 1 || win > 8192 || stride < 1 || stride > 8192 || dilation < 1 || dilation > maxDil) {
        return false;
    }
    return true;
}

inline uint32_t SwgComputeCacheMode(int64_t N, int64_t C, int64_t eP, int64_t fullSpan, int64_t totBytes)
{
    if (totBytes < (16LL << 20)) {
        return 0u;
    }
    int64_t inSpanElems = (eP > 0) ? SwgClampMax(fullSpan, N) : 0;
    const int64_t totalRwBytes = inSpanElems * C * 4LL + totBytes;
    const int64_t l2Bytes = SwgQueryL2CacheBytes();
    return (totalRwBytes > l2Bytes || totBytes > ((l2Bytes * 7LL) >> 3)) ? 1u : 0u;
}

inline SwgDispatchCtx SwgBuildDispatchCtx(
    void* x, void* out, void* index, aclrtStream stream,
    int64_t N, int64_t C, int64_t win, int64_t stride, int64_t dilation,
    int64_t availCores, int64_t P)
{
    SwgDispatchCtx ctx;
    ctx.x = x;
    ctx.out = out;
    ctx.index = index;
    ctx.stream = stream;
    ctx.N = N;
    ctx.C = C;
    ctx.win = win;
    ctx.stride = stride;
    ctx.dilation = dilation;
    ctx.availCores = availCores;
    ctx.P = P;
    ctx.eP = (win == 1) ? 1 : P;
    ctx.eW = (win == 1) ? P : win;
    ctx.eS = (win == 1) ? ((stride == 1) ? P : 0) : stride;
    ctx.eD = (win == 1) ? stride : dilation;
    ctx.totalPts = P * win;
    ctx.outBytes = ctx.totalPts * C * 4LL;
    ctx.totBytes = ctx.outBytes + ctx.totalPts * 4LL;
    ctx.fullSpan = (ctx.eP - 1) * ctx.eS + (ctx.eW - 1) * ctx.eD + 1;
    ctx.cacheMode = SwgComputeCacheMode(N, C, ctx.eP, ctx.fullSpan, ctx.totBytes);
    ctx.allAligned32 = (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out) |
                          reinterpret_cast<uintptr_t>(index)) & 31ULL) == 0ULL);
    return ctx;
}

inline int32_t SwgLaunchContigOneShot(
    const SwgDispatchCtx& ctx, uint32_t blocks, uint32_t unitPts,
    uint32_t uBase, uint32_t uRem, uint64_t maxCorePts)
{
    if (ctx.allAligned32 && uRem == 0u &&
        static_cast<uint64_t>(blocks) * maxCorePts == static_cast<uint64_t>(ctx.totalPts) &&
        (maxCorePts & 7ULL) == 0ULL) {
        return SwgToAclStatus(aclrtlaunch_sliding_contig_uniform_kernel(
            blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
            static_cast<uint32_t>(maxCorePts), static_cast<uint32_t>(ctx.C)));
    }
    if (ctx.allAligned32 && ((ctx.totalPts & 127LL) == 0LL) && uBase < (1u << 18) && uRem < (1u << 10)) {
        const uint64_t cfg = static_cast<uint64_t>(ctx.C) |
                             (static_cast<uint64_t>(uBase) << 10) |
                             (static_cast<uint64_t>(uRem) << 28);
        return SwgToAclStatus(aclrtlaunch_sliding_contig_oneshot_a32_kernel(
            blocks, ctx.stream, ctx.x, ctx.out, ctx.index, cfg));
    }
    const uint32_t aligned32 = (ctx.allAligned32 && ((ctx.totalPts & 7LL) == 0LL)) ? 1u : 0u;
    return SwgToAclStatus(aclrtlaunch_sliding_contig_oneshot_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.totalPts), static_cast<uint32_t>(ctx.C),
        unitPts, uBase, uRem, aligned32));
}

inline bool SwgTryDispatchContig(const SwgDispatchCtx& ctx, int32_t& status)
{
    if (!((ctx.dilation == 1 && ctx.stride == ctx.win) || (ctx.win == 1 && ctx.stride == 1))) {
        return false;
    }
    if (ctx.totalPts <= 64LL && ctx.outBytes <= 8192LL) {
        status = SwgToAclStatus(aclrtlaunch_sliding_micro_contig_kernel(
            1u, ctx.stream, ctx.x, ctx.out, ctx.index,
            static_cast<uint32_t>(ctx.totalPts), static_cast<uint32_t>(ctx.outBytes)));
        return true;
    }
    const uint32_t unitPts = 128u;
    const uint32_t totalUnits = static_cast<uint32_t>((ctx.totalPts + unitPts - 1LL) / unitPts);
    const uint32_t blocks = SwgPickTaskCores(totalUnits, ctx.totBytes, ctx.availCores);
    uint32_t uBase = 0u;
    uint32_t uRem = 0u;
    SwgSplitWork(totalUnits, blocks, uBase, uRem);
    uint64_t maxCorePts = static_cast<uint64_t>(uBase + ((uRem > 0u) ? 1u : 0u)) * unitPts;
    if (maxCorePts > static_cast<uint64_t>(ctx.totalPts)) {
        maxCorePts = static_cast<uint64_t>(ctx.totalPts);
    }
    if ((maxCorePts * static_cast<uint64_t>(ctx.C) * 4ULL) <= 81920ULL && (maxCorePts * 4ULL) <= 81920ULL) {
        status = SwgLaunchContigOneShot(ctx, blocks, unitPts, uBase, uRem, maxCorePts);
        return true;
    }
    status = SwgToAclStatus(aclrtlaunch_sliding_contig_stream_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.totalPts), static_cast<uint32_t>(ctx.C),
        unitPts, uBase, uRem, ctx.cacheMode));
    return true;
}

inline bool SwgTryDispatchMicroGather(const SwgDispatchCtx& ctx, int32_t& status)
{
    if (ctx.C == 1 && ctx.totalPts <= 64LL && ctx.fullSpan <= 4096LL) {
        const uint64_t cfg = static_cast<uint64_t>(ctx.eP) | (static_cast<uint64_t>(ctx.eW) << 8) |
                             (static_cast<uint64_t>(ctx.eS) << 16) | (static_cast<uint64_t>(ctx.eD) << 32);
        status = SwgToAclStatus(aclrtlaunch_sliding_micro_gather_c1_kernel(
            1u, ctx.stream, ctx.x, ctx.out, ctx.index, cfg));
        return true;
    }
    if (ctx.C == 2 && ctx.eW == 4 && ctx.eP >= 4 && ctx.eP <= 64 && (ctx.fullSpan * 2LL) <= 4096LL) {
        const uint64_t outA32 = ((reinterpret_cast<uintptr_t>(ctx.out) & 31ULL) == 0ULL) ? 1ULL : 0ULL;
        const uint64_t cfg = static_cast<uint64_t>(ctx.eP) | (static_cast<uint64_t>(ctx.eS) << 8) |
                             (static_cast<uint64_t>(ctx.eD) << 24) | (outA32 << 40);
        status = SwgToAclStatus(aclrtlaunch_sliding_micro_gather_c2w4_kernel(
            1u, ctx.stream, ctx.x, ctx.out, ctx.index, cfg));
        return true;
    }
    if (ctx.totalPts <= 256LL && (ctx.totalPts * ctx.C) <= 512LL && (ctx.fullSpan * ctx.C) <= 4096LL) {
        status = SwgToAclStatus(aclrtlaunch_sliding_micro_gather_gen_kernel(
            1u, ctx.stream, ctx.x, ctx.out, ctx.index,
            static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
            static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.eD), static_cast<uint32_t>(ctx.C)));
        return true;
    }
    return false;
}

inline bool SwgCanUseTinyVcopy(const SwgDispatchCtx& ctx)
{
    const bool validW = (ctx.eW == 8 || ctx.eW == 16 || ctx.eW == 32 || ctx.eW == 64);
    if (!ctx.allAligned32 || ctx.eD != 1 || !validW || ((ctx.eS * ctx.C) & 7LL) != 0LL) {
        return false;
    }
    if (((ctx.eW * ctx.C) >> 3) > 3LL || ((ctx.eS * ctx.C) >> 3) > 31LL) {
        return false;
    }
    return (ctx.fullSpan * ctx.C * 4LL) <= 32768LL && ctx.outBytes <= 16384LL &&
           ctx.totalPts <= 4096LL && ctx.totBytes <= 16384LL;
}

inline bool SwgTryDispatchTinyVcopy(const SwgDispatchCtx& ctx, int32_t& status)
{
    if (!SwgCanUseTinyVcopy(ctx)) {
        return false;
    }
    if (ctx.eW == 8 && ctx.C == 1) {
        const uint64_t cfg = static_cast<uint64_t>(ctx.eP) | (static_cast<uint64_t>(ctx.eS) << 12);
        status = SwgToAclStatus(aclrtlaunch_sliding_tiny_vcopy_w8_kernel(
            1u, ctx.stream, ctx.x, ctx.out, ctx.index, cfg));
        return true;
    }
    const uint64_t cfg = static_cast<uint64_t>(ctx.eP) | (static_cast<uint64_t>(ctx.eW) << 12) |
                         (static_cast<uint64_t>(ctx.eS) << 20) | (static_cast<uint64_t>(ctx.C) << 36);
    status = SwgToAclStatus(aclrtlaunch_sliding_tiny_vcopy_kernel(
        1u, ctx.stream, ctx.x, ctx.out, ctx.index, cfg));
    return true;
}

inline bool SwgTryDispatchD2Reuse(const SwgDispatchCtx& ctx, int32_t& status)
{
    if (ctx.C != 1 || ctx.eD != 2 || ctx.eW < 256 || ctx.eW > 2048 || (ctx.eW & 63LL) != 0LL) {
        return false;
    }
    if (ctx.eS <= 0 || (ctx.eS & 15LL) != 0LL || ctx.eS >= 2LL * ctx.eW) {
        return false;
    }
    const uint32_t blocks = SwgPickWindowCores(ctx.eP, ctx.eW, ctx.C, ctx.availCores);
    uint32_t pBase = 0u;
    uint32_t pRem = 0u;
    SwgSplitWork(static_cast<uint32_t>(ctx.eP), blocks, pBase, pRem);
    const int64_t kOut = 16384LL / ctx.eW;
    const int64_t kIn = (5504LL - (2LL * ctx.eW - 1LL)) / ctx.eS + 1LL;
    const int64_t maxP = static_cast<int64_t>(pBase + ((pRem > 0u) ? 1u : 0u));
    const int64_t cap = SwgClampMin(SwgClampMax((kOut < kIn) ? kOut : kIn, maxP), 1LL);
    status = SwgToAclStatus(aclrtlaunch_sliding_d2_reuse_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
        static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(cap), pBase, pRem, ctx.cacheMode));
    return true;
}

inline bool SwgTryDispatchD1OneShot(const SwgDispatchCtx& ctx, int64_t winBytes, int32_t& status)
{
    if (!ctx.allAligned32 || winBytes > 16384LL) {
        return false;
    }
    uint32_t unitLog2 = 0u;
    for (uint32_t lg = 0u; lg <= 3u; ++lg) {
        const int64_t uW = 1LL << lg;
        if (((winBytes * uW) & 511LL) == 0LL && (((ctx.eW * 4LL) * uW) & 511LL) == 0LL) {
            unitLog2 = lg;
            break;
        }
    }
    int64_t unitWin = 1LL << unitLog2;
    if ((ctx.eP % unitWin) != 0LL) {
        unitLog2 = 0u;
        unitWin = 1LL;
    }
    const int64_t numUnits = ctx.eP / unitWin;
    uint32_t osBlocks = SwgPickWindowCores(ctx.eP, ctx.eW, ctx.C, ctx.availCores);
    if (static_cast<int64_t>(osBlocks) > numUnits) {
        osBlocks = SwgSnapCoreDivisor(numUnits, numUnits, ctx.availCores);
    }
    uint32_t uBase = 0u;
    uint32_t uRem = 0u;
    SwgSplitWork(static_cast<uint32_t>(numUnits), osBlocks, uBase, uRem);
    const int64_t maxMyP = static_cast<int64_t>(uBase + ((uRem > 0u) ? 1u : 0u)) * unitWin;
    const int64_t span1Shot = (maxMyP > 0LL) ? (((maxMyP - 1LL) * ctx.eS + ctx.eW) * ctx.C * 4LL) : 0LL;
    if (osBlocks > 1024u || uBase > 2047u || uRem > 1023u || maxMyP < 1LL ||
        span1Shot > 65536LL || (maxMyP * winBytes) > 65536LL || (maxMyP * ctx.eW) > 8192LL) {
        return false;
    }
    const uint64_t cfg = static_cast<uint64_t>(ctx.eW) | (static_cast<uint64_t>(ctx.eS) << 13) |
                         (static_cast<uint64_t>(ctx.C) << 26) | (static_cast<uint64_t>(uBase) << 35) |
                         (static_cast<uint64_t>(uRem) << 46) | (static_cast<uint64_t>(unitLog2) << 56);
    status = SwgToAclStatus(aclrtlaunch_sliding_d1_vcopy_oneshot_kernel(
        osBlocks, ctx.stream, ctx.x, ctx.out, ctx.index, cfg));
    return true;
}

inline bool SwgIsD1OverlapAligned(const SwgDispatchCtx& ctx)
{
    return ctx.eD == 1 && ctx.eS > 0 && ctx.eS < ctx.eW &&
           (ctx.eW & 7LL) == 0LL && ((ctx.eS * ctx.C) & 7LL) == 0LL && ctx.eW <= 4096;
}

inline bool SwgTryDispatchD1SmallWin(const SwgDispatchCtx& ctx, int32_t& status)
{
    const int64_t winBytes = ctx.eW * ctx.C * 4LL;
    if (!SwgIsD1OverlapAligned(ctx) || winBytes <= 0 || winBytes > 53248LL) {
        return false;
    }
    if (SwgTryDispatchD1OneShot(ctx, winBytes, status)) {
        return true;
    }
    const int64_t strideBytes = ctx.eS * ctx.C * 4LL;
    const uint32_t blocks = SwgPickWindowCores(ctx.eP, ctx.eW, ctx.C, ctx.availCores);
    uint32_t pBase = 0u;
    uint32_t pRem = 0u;
    SwgSplitWork(static_cast<uint32_t>(ctx.eP), blocks, pBase, pRem);

    const int64_t kMaxOut = 65536LL / winBytes;
    const int64_t kMaxIdx = 16384LL / ctx.eW;
    const int64_t kMaxX = (winBytes <= 22528LL && strideBytes > 0) ? ((22528LL - winBytes) / strideBytes + 1LL) : 0LL;
    const int64_t kMaxCoal = SwgClampMax((kMaxOut < kMaxIdx) ? kMaxOut : kMaxIdx, kMaxX);
    if (winBytes <= 16384LL && (kMaxCoal >= 2LL || winBytes < 1024LL || (winBytes & 511LL) != 0LL)) {
        status = SwgToAclStatus(aclrtlaunch_sliding_d1_vcopy_coal64_kernel(
            blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
            static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
            static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.C), pBase, pRem, ctx.cacheMode));
        return true;
    }
    status = SwgToAclStatus(aclrtlaunch_sliding_d1_batch_reuse_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
        static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.C), pBase, pRem, ctx.cacheMode));
    return true;
}

inline int32_t SwgLaunchD1RingQ2(
    const SwgDispatchCtx& ctx, uint32_t blocks, uint32_t pBase, uint32_t pRem, int64_t strideBytes)
{
    const int64_t maxMyP = static_cast<int64_t>(pBase + ((pRem > 0u) ? 1u : 0u));
    const int64_t ubPat6 = (5LL * strideBytes + 255LL) & ~255LL;
    const int64_t ubIdx6 = ((ubPat6 + (ctx.eW << 2) + 255LL) & ~255LL) + 256LL;
    const bool use6Slot = (6LL * strideBytes <= 196608LL) && (ubIdx6 < 196608LL) &&
                          (maxMyP * (ctx.eW << 2) <= (196608LL - ubIdx6));
    if (use6Slot) {
        return SwgToAclStatus(aclrtlaunch_sliding_d1_ring_q2_kernel(
            blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
            static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
            static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.C), pBase, pRem, ctx.cacheMode));
    }
    return SwgToAclStatus(aclrtlaunch_sliding_d1_ring_q2_stream_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
        static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.C), pBase, pRem, ctx.cacheMode));
}

inline bool SwgTryDispatchD1Ring(const SwgDispatchCtx& ctx, int32_t& status)
{
    const int64_t winBytes = ctx.eW * ctx.C * 4LL;
    if (!SwgIsD1OverlapAligned(ctx) || (ctx.eW % ctx.eS) != 0 || winBytes <= 53248LL) {
        return false;
    }
    const int64_t strideBytes = ctx.eS * ctx.C * 4LL;
    const int64_t q = ctx.eW / ctx.eS;
    if (q < 2 || q > 4 || (q + 2) * strideBytes > 135168LL) {
        return false;
    }
    const uint32_t blocks = SwgPickWindowCores(ctx.eP, ctx.eW, ctx.C, ctx.availCores);
    uint32_t pBase = 0u;
    uint32_t pRem = 0u;
    SwgSplitWork(static_cast<uint32_t>(ctx.eP), blocks, pBase, pRem);
    if (q == 2 && ctx.allAligned32 && (ctx.eW & 63LL) == 0LL && ctx.eW <= 2048 && (5LL * strideBytes) <= 163840LL) {
        status = SwgLaunchD1RingQ2(ctx, blocks, pBase, pRem, strideBytes);
        return true;
    }
    status = SwgToAclStatus(aclrtlaunch_sliding_d1_ring_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
        static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.C), pBase, pRem, ctx.cacheMode));
    return true;
}

inline bool SwgTryDispatchUbVgather(const SwgDispatchCtx& ctx, int32_t& status)
{
    const int64_t eSpan = (ctx.eW - 1) * ctx.eD + 1;
    if (ctx.win <= 1 || ctx.eS <= 0 || (eSpan * ctx.C * 4LL) > 32768LL ||
        (ctx.eW * ctx.C) > 4032LL || ctx.eW > 4032LL) {
        return false;
    }
    const int64_t kMaxOut = 4032LL / (ctx.eW * ctx.C);
    const int64_t kMaxSpan = (8192LL / ctx.C - eSpan) / ctx.eS + 1LL;
    int64_t K = (kMaxOut < kMaxSpan) ? kMaxOut : kMaxSpan;
    if (ctx.eS > eSpan * 8LL) {
        K = 1;
    }
    K = SwgClampMax(SwgClampMin(K, 1LL), ctx.eP);

    const uint32_t blocks = SwgPickWindowCores(ctx.eP, ctx.eW, ctx.C, ctx.availCores);
    uint32_t pBase = 0u;
    uint32_t pRem = 0u;
    SwgSplitWork(static_cast<uint32_t>(ctx.eP), blocks, pBase, pRem);
    const int64_t maxMyP = static_cast<int64_t>(pBase + ((pRem > 0u) ? 1u : 0u));
    K = SwgClampMin(SwgClampMax(K, maxMyP), 1LL);

    const float invW = static_cast<float>((1.0 + 2e-7) / static_cast<double>(ctx.eW));
    const float invC = static_cast<float>((1.0 + 2e-7) / static_cast<double>(ctx.C));
    status = SwgToAclStatus(aclrtlaunch_sliding_ub_vgather_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index,
        static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(ctx.eW),
        static_cast<uint32_t>(ctx.eS), static_cast<uint32_t>(ctx.eD),
        static_cast<uint32_t>(ctx.C), static_cast<uint32_t>(K) | (ctx.cacheMode << 24),
        pBase, pRem, invW, invC));
    return true;
}

inline int64_t SwgSelectChunkPts(const SwgDispatchCtx& ctx, bool directNoGather, bool& useContigSpan)
{
    useContigSpan = false;
    int64_t chunkPts = 1;
    if (directNoGather) {
        chunkPts = SwgClampMax(16384LL / ctx.C, 4095LL);
    } else {
        const int64_t stepBytes = ctx.eD * ctx.C * 4LL;
        if (stepBytes <= 256LL && ctx.eD > 0 && (8192LL / ctx.C >= ctx.eD)) {
            const int64_t cSpan = (8192LL / ctx.C - 1LL) / ctx.eD + 1LL;
            chunkPts = SwgClampMax((cSpan < (4032LL / ctx.C)) ? cSpan : (4032LL / ctx.C), 4095LL);
            useContigSpan = (chunkPts >= 8LL);
        }
        if (!useContigSpan) {
            const int64_t pitchElems = (ctx.C + 7LL) & ~7LL;
            const int64_t cIn = 8192LL / pitchElems;
            chunkPts = SwgClampMax((cIn < (4032LL / ctx.C)) ? cIn : (4032LL / ctx.C), 4095LL);
        }
    }
    return SwgClampMin(SwgClampMax(chunkPts, ctx.eW), 1LL);
}

inline int32_t SwgDispatchChunkedGeneral(const SwgDispatchCtx& ctx)
{
    const bool directNoGather = (ctx.eD == 1) || ((ctx.C & 7LL) == 0LL);
    bool useContigSpan = false;
    const int64_t rawChunkPts = SwgSelectChunkPts(ctx, directNoGather, useContigSpan);
    const int64_t chunkPts = (rawChunkPts > 0) ? rawChunkPts : 1;
    const int64_t pieces = (ctx.eW + chunkPts - 1) / chunkPts;
    const int64_t tasks = ctx.eP * pieces;
    const uint32_t blocks = SwgPickTaskCores(tasks, ctx.totBytes, ctx.availCores);
    uint32_t tBase = 0u;
    uint32_t tRem = 0u;
    SwgSplitWork(static_cast<uint32_t>(tasks), blocks, tBase, tRem);
    const float invC = static_cast<float>((1.0 + 2e-7) / static_cast<double>(ctx.C));
    const uint32_t modeFlags = (directNoGather ? 1u : 0u) | (useContigSpan ? 2u : 0u) | (ctx.cacheMode << 2);
    const uint64_t packWS = static_cast<uint64_t>(static_cast<uint32_t>(ctx.eW)) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(ctx.eS)) << 32);
    const uint64_t packDC = static_cast<uint64_t>(static_cast<uint32_t>(ctx.eD)) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(ctx.C)) << 16) |
                            (static_cast<uint64_t>(modeFlags) << 32);
    return SwgToAclStatus(aclrtlaunch_sliding_chunked_general_kernel(
        blocks, ctx.stream, ctx.x, ctx.out, ctx.index, packWS, packDC,
        static_cast<uint32_t>(ctx.eP), static_cast<uint32_t>(chunkPts),
        static_cast<uint32_t>(pieces), tBase, tRem, invC));
}

inline bool SwgTryDispatchFastPaths(const SwgDispatchCtx& ctx, int32_t& status)
{
    if (SwgTryDispatchContig(ctx, status) || SwgTryDispatchMicroGather(ctx, status) ||
        SwgTryDispatchTinyVcopy(ctx, status) || SwgTryDispatchD2Reuse(ctx, status)) {
        return true;
    }
    return SwgTryDispatchD1SmallWin(ctx, status) || SwgTryDispatchD1Ring(ctx, status) ||
           SwgTryDispatchUbVgather(ctx, status);
}

}  // namespace

extern "C" int32_t aclnnSlidingWindowGather(
    void* x, void* out, void* index,
    int64_t numSteps, int64_t channels,
    int64_t win, int64_t stride, int64_t dilation,
    int64_t availableCoreNum, void* stream)
{
    if (!stream || availableCoreNum < 1 || !SwgValidateDimensions(numSteps, channels, win, stride, dilation)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int64_t span = (win - 1) * dilation + 1;
    const int64_t safeStride = (stride > 0) ? stride : 1;
    const int64_t P = (numSteps >= span) ? ((numSteps - span) / safeStride + 1) : 0;
    if (P > 1000000 || (P * win * channels) > 50000000) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto aclStream = reinterpret_cast<aclrtStream>(stream);
    if (P == 0) {
        return SwgToAclStatus(aclrtlaunch_sliding_noop_kernel(1u, aclStream));
    }
    if (!x || !out || !index) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const SwgDispatchCtx ctx = SwgBuildDispatchCtx(
        x, out, index, aclStream, numSteps, channels, win, stride, dilation, availableCoreNum, P);
    int32_t status = ACL_SUCCESS;
    if (SwgTryDispatchFastPaths(ctx, status)) {
        return status;
    }
    return SwgDispatchChunkedGeneral(ctx);
}
