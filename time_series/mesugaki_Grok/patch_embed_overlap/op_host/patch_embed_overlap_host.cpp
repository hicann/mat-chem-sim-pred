/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "patch_embed_overlap_host.h"

#include <cstdint>
#include <cstring>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_patch_copy1d_tiny_a32_mdcci(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t blks);
uint32_t aclrtlaunch_patch_copy1d_tiny_a32(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t blks, uint32_t total_mask);
uint32_t aclrtlaunch_patch_copy1d_tiny_gen(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_copy1d_fast_a32_m64(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_copy1d_fast_a32(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_copy1d_med(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t total_z_bytes, uint64_t total_mask, uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem);
uint32_t aclrtlaunch_patch_copy1d_large(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t total_z_bytes, uint64_t total_mask, uint32_t z_base, uint32_t z_rem, uint32_t m_base, uint32_t m_rem);
uint32_t aclrtlaunch_patch_pad_tiny_small(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t L, uint32_t D, uint32_t is_last);
uint32_t aclrtlaunch_patch_pad_tiny_wide(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_pad_general(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t R, uint32_t L, uint32_t D, uint32_t is_last, uint32_t K, uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem, float invD);
uint32_t aclrtlaunch_patch_aligned_vcopy_oneshot_db48(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg0, uint64_t cfg1);
uint32_t aclrtlaunch_patch_aligned_vcopy_stream_db2(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg0, uint64_t cfg1);
uint32_t aclrtlaunch_patch_aligned_vcopy_multirow(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K, uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem);
uint32_t aclrtlaunch_patch_aligned_vcopy_subrow(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t tileP, uint32_t chunks, uint32_t t_base, uint32_t t_rem, uint32_t m_base, uint32_t m_rem);
uint32_t aclrtlaunch_patch_gather_tiny_micro(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S);
uint32_t aclrtlaunch_patch_gather_tiny_d8_p64(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_gather_tiny_d8(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_gather_tiny_pd8(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg);
uint32_t aclrtlaunch_patch_gather_d8_oneshot_p64(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg0, uint64_t cfg1);
uint32_t aclrtlaunch_patch_gather_d8_grouped_p64(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint64_t cfg0, uint64_t cfg1);
uint32_t aclrtlaunch_patch_gather_d8_multirow(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K, uint32_t r_base, uint32_t r_rem, uint32_t m_base, uint32_t m_rem);
uint32_t aclrtlaunch_patch_gather_general(uint32_t blockDim, aclrtStream stream, void* x, void* z, void* mask, uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S, uint32_t K_or_tileP, uint32_t chunks, uint32_t t_base, uint32_t t_rem, uint32_t m_base, uint32_t m_rem, float invPD, float invD);
}

namespace {

constexpr int64_t kPeoVcInMaxElems = 30720LL / 4LL;
constexpr int64_t kPeoVcOutMaxElems = 63488LL / 4LL;

struct PeoLaunchCtx {
    void* x;
    void* z;
    void* padMask;
    aclrtStream stream;
    uint64_t xAddr;
    uint64_t zAddr;
    uint64_t mAddr;
    int64_t R;
    int64_t L;
    int64_t D;
    int64_t S;
    int64_t P;
    int64_t availCores;
    bool isLast;
};

struct PeoSplitInfo {
    uint32_t blocks;
    uint32_t tBase;
    uint32_t tRem;
    uint32_t mBase;
    uint32_t mRem;
};

inline bool PeoInRange(int64_t val, int64_t lo, int64_t hi)
{
    return (val >= lo) && (val <= hi);
}

inline int32_t PeoToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline uint64_t PeoPackMaskCfg1(int64_t totalMask, uint32_t mBase, uint32_t mRem)
{
    return static_cast<uint64_t>(totalMask) |
           (static_cast<uint64_t>(mBase) << 28) |
           (static_cast<uint64_t>(mRem) << 48);
}

inline uint32_t PeoSnapCoreDivisor(int64_t desired, int64_t limit, int64_t availableCoreNum)
{
    if (limit <= 1 || availableCoreNum <= 1) {
        return 1u;
    }
    if (desired < 1) {
        desired = 1;
    }
    if (desired > limit) {
        desired = limit;
    }
    if (desired == availableCoreNum) {
        return static_cast<uint32_t>(availableCoreNum);
    }
    int64_t bestDown = 1;
    int64_t bestUp = -1;
    for (int64_t d = 1; d <= limit; ++d) {
        if ((availableCoreNum % d) != 0) {
            continue;
        }
        if (d <= desired) {
            bestDown = d;
        }
        if (d >= desired && bestUp < 0) {
            bestUp = d;
        }
    }
    const int64_t chosen = (bestUp > 0 && (bestUp - desired) <= (desired - bestDown)) ? bestUp : bestDown;
    return static_cast<uint32_t>(chosen);
}

inline uint32_t PeoPickCores(
    int64_t tasks, int64_t totalZBytes, int64_t availableCoreNum, int64_t bytesPerCore = 2048LL)
{
    if (tasks <= 1 || totalZBytes <= 8192LL || availableCoreNum <= 1 || bytesPerCore <= 0) {
        return 1u;
    }
    int64_t singleWave = availableCoreNum / 2;
    if (singleWave < 1) {
        singleWave = 1;
    }
    const int64_t maxCores = (totalZBytes >= (24LL << 20)) ? availableCoreNum : singleWave;
    const int64_t safeBpc = (bytesPerCore > 0) ? bytesPerCore : 1;
    int64_t byBytes = totalZBytes / safeBpc;
    if (byBytes < 1) {
        byBytes = 1;
    }
    int64_t limit = (tasks < maxCores) ? tasks : maxCores;
    if (limit > byBytes) {
        limit = byBytes;
    }
    if (limit < 1) {
        limit = 1;
    }
    uint32_t c = PeoSnapCoreDivisor(limit, limit, availableCoreNum);
    if (c == 8u && (availableCoreNum % 10 == 0) && totalZBytes < 32768LL) {
        c = 4u;
    }
    return c;
}

inline void PeoDivModU64(uint64_t total, uint32_t blocks, uint32_t& base, uint32_t& rem)
{
    if (blocks == 0u) {
        base = 0u;
        rem = 0u;
        return;
    }
    base = static_cast<uint32_t>(total / static_cast<uint64_t>(blocks));
    rem = static_cast<uint32_t>(total % static_cast<uint64_t>(blocks));
}

inline PeoSplitInfo PeoBuildSplit(
    uint64_t tasks, int64_t totalZBytes, int64_t totalMask, int64_t availCores, int64_t bytesPerCore = 2048LL)
{
    PeoSplitInfo sp{};
    sp.blocks = PeoPickCores(static_cast<int64_t>(tasks), totalZBytes, availCores, bytesPerCore);
    PeoDivModU64(tasks, sp.blocks, sp.tBase, sp.tRem);
    PeoDivModU64((static_cast<uint64_t>(totalMask) + 511ULL) >> 9, sp.blocks, sp.mBase, sp.mRem);
    return sp;
}

inline bool PeoRangesDisjoint64(uint64_t aAddr, uint64_t aBytes, uint64_t bAddr, uint64_t bBytes)
{
    const uint64_t a0 = aAddr & ~63ULL;
    const uint64_t a1 = (aAddr + aBytes + 63ULL) & ~63ULL;
    const uint64_t b0 = bAddr & ~63ULL;
    const uint64_t b1 = (bAddr + bBytes + 63ULL) & ~63ULL;
    return (a1 <= b0) || (b1 <= a0);
}

inline bool PeoValidateShape(
    int64_t batch, int64_t channels, int64_t seqLen, int64_t patchLen, int64_t stride)
{
    if (!PeoInRange(batch, 1, 4096) || !PeoInRange(channels, 1, 64) || !PeoInRange(seqLen, 1, 4096)) {
        return false;
    }
    return PeoInRange(patchLen, 2, 512) && PeoInRange(stride, 1, patchLen);
}

inline bool PeoValidateAndBuildCtx(
    void* x, void* z, void* padMask,
    int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, const char* pad,
    int64_t availableCoreNum, void* stream, PeoLaunchCtx& ctx)
{
    if (!x || !z || !padMask || !stream || availableCoreNum < 1) {
        return false;
    }
    if (!PeoValidateShape(batch, channels, seqLen, patchLen, stride)) {
        return false;
    }
    const bool isLast = (pad != nullptr) && (std::strcmp(pad, "last") == 0);
    if (pad != nullptr && !isLast && std::strcmp(pad, "zero") != 0) {
        return false;
    }
    const int64_t R = batch * channels;
    const int64_t safeStride = (stride > 0) ? stride : 1;
    const int64_t safePatchLen = (patchLen > 0) ? patchLen : 1;
    const int64_t P = (seqLen < patchLen) ? 1 : ((seqLen - patchLen) / safeStride + 1);
    if (R * P > (1LL << 27) / safePatchLen) {
        return false;
    }
    ctx = PeoLaunchCtx{
        x, z, padMask, reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint64_t>(x), reinterpret_cast<uint64_t>(z), reinterpret_cast<uint64_t>(padMask),
        R, seqLen, patchLen, stride, P, availableCoreNum, isLast
    };
    return true;
}

inline int32_t PeoDispatchShortPad(const PeoLaunchCtx& ctx)
{
    if (ctx.R == 1) {
        if (ctx.D <= 32) {
            return PeoToAclStatus(aclrtlaunch_patch_pad_tiny_small(
                1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.L),
                static_cast<uint32_t>(ctx.D), ctx.isLast ? 1u : 0u));
        }
        const uint64_t cfg = static_cast<uint64_t>(ctx.L) |
                             (static_cast<uint64_t>(ctx.D) << 16) |
                             ((ctx.isLast ? 1ULL : 0ULL) << 32);
        return PeoToAclStatus(aclrtlaunch_patch_pad_tiny_wide(1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg));
    }
    const PeoSplitInfo sp = PeoBuildSplit(static_cast<uint64_t>(ctx.R), ctx.R * ctx.D * 4LL, ctx.R, ctx.availCores);
    const int64_t maxKIn = 8184LL / ctx.L;
    const int64_t maxKOut = 8128LL / ctx.D;
    int64_t K = (maxKIn < maxKOut) ? maxKIn : maxKOut;
    while (K > 1 && (((K * ctx.L + 7LL) & ~7LL) >= 8192LL || (((K * ctx.D + 63LL) & ~63LL) > 8192LL))) {
        --K;
    }
    const int64_t maxRpc = (sp.blocks > 0u) ? ((ctx.R + sp.blocks - 1) / sp.blocks) : ctx.R;
    if (K > maxRpc) {
        K = maxRpc;
    }
    if (K < 1) {
        K = 1;
    }
    const float invD = static_cast<float>((1.0 + 2e-7) / static_cast<double>(ctx.D));
    return PeoToAclStatus(aclrtlaunch_patch_pad_general(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
        static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.D), ctx.isLast ? 1u : 0u,
        static_cast<uint32_t>(K), sp.tBase, sp.tRem, sp.mBase, sp.mRem, invD));
}

inline int32_t PeoDispatchCopy1dTiny(const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask)
{
    const uint64_t zBytesU = static_cast<uint64_t>(totalZBytes);
    const bool aligned32 = (((ctx.xAddr | ctx.zAddr | zBytesU) & 31ULL) == 0ULL);
    if (aligned32 && totalMask == 64LL && (ctx.mAddr & 63ULL) == 0ULL &&
        PeoRangesDisjoint64(ctx.mAddr, 64ULL, ctx.zAddr, zBytesU) &&
        PeoRangesDisjoint64(ctx.mAddr, 64ULL, ctx.xAddr, zBytesU)) {
        return PeoToAclStatus(aclrtlaunch_patch_copy1d_tiny_a32_mdcci(
            1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(zBytesU >> 5)));
    }
    if (aligned32 && totalMask <= 64LL) {
        return PeoToAclStatus(aclrtlaunch_patch_copy1d_tiny_a32(
            1u, ctx.stream, ctx.x, ctx.z, ctx.padMask,
            static_cast<uint32_t>(zBytesU >> 5), static_cast<uint32_t>(totalMask)));
    }
    const uint64_t cfg = zBytesU | (static_cast<uint64_t>(totalMask) << 16);
    return PeoToAclStatus(aclrtlaunch_patch_copy1d_tiny_gen(1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg));
}

inline bool PeoTryLaunchCopy1dFastA32(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp,
    int64_t totalZBytes, int64_t totalMask, uint64_t maxCoreBytes, int32_t& status)
{
    if (((ctx.xAddr | ctx.zAddr) & 31ULL) != 0ULL || (static_cast<uint64_t>(totalZBytes) & 511ULL) != 0ULL ||
        maxCoreBytes > 163840ULL || sp.tBase > 65535u || sp.tRem > 255u) {
        return false;
    }
    const uint64_t maskA32 = (((ctx.mAddr | static_cast<uint64_t>(totalMask)) & 31ULL) == 0ULL) ? 1ULL : 0ULL;
    const uint64_t baseCfg = static_cast<uint64_t>(sp.tBase) |
                             (static_cast<uint64_t>(sp.tRem) << 16) |
                             (static_cast<uint64_t>(totalMask) << 24);
    if (totalMask <= 64LL) {
        status = PeoToAclStatus(aclrtlaunch_patch_copy1d_fast_a32_m64(
            sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, baseCfg | (maskA32 << 32)));
        return true;
    }
    if (totalMask <= 1024LL) {
        status = PeoToAclStatus(aclrtlaunch_patch_copy1d_fast_a32(
            sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, baseCfg | (maskA32 << 40)));
        return true;
    }
    return false;
}

inline int32_t PeoDispatchCopy1d(const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask)
{
    if (totalZBytes <= 8192LL) {
        return PeoDispatchCopy1dTiny(ctx, totalZBytes, totalMask);
    }
    const uint64_t zChunks = (static_cast<uint64_t>(totalZBytes) + 511ULL) >> 9;
    const PeoSplitInfo sp = PeoBuildSplit(zChunks, totalZBytes, totalMask, ctx.availCores, 16384LL);
    const uint64_t maxCoreBytes = static_cast<uint64_t>(sp.tBase + (sp.tRem > 0u ? 1u : 0u)) << 9;
    int32_t status = ACL_SUCCESS;
    if (PeoTryLaunchCopy1dFastA32(ctx, sp, totalZBytes, totalMask, maxCoreBytes, status)) {
        return status;
    }
    if (maxCoreBytes <= 163840ULL) {
        return PeoToAclStatus(aclrtlaunch_patch_copy1d_med(
            sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask,
            static_cast<uint64_t>(totalZBytes), static_cast<uint64_t>(totalMask),
            sp.tBase, sp.tRem, sp.mBase, sp.mRem));
    }
    return PeoToAclStatus(aclrtlaunch_patch_copy1d_large(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask,
        static_cast<uint64_t>(totalZBytes), static_cast<uint64_t>(totalMask),
        sp.tBase, sp.tRem, sp.mBase, sp.mRem));
}

inline bool PeoSplitFitsBitfield(const PeoSplitInfo& sp, uint32_t maxRBase)
{
    return sp.tBase <= maxRBase && sp.tRem <= 255u && sp.mBase <= 1048575u && sp.mRem <= 255u;
}

inline bool PeoFitsVcopyDb48(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp,
    bool xzA32, int64_t db, int64_t sb, int64_t pd, int64_t maxRpc, int64_t totalMask)
{
    if (!xzA32 || db < 4 || db > 8 || ctx.P > 255 || sb > 255) {
        return false;
    }
    if (totalMask <= 1024LL || totalMask >= (1LL << 28)) {
        return false;
    }
    return maxRpc * ctx.L <= 16384LL && maxRpc * pd <= 26624LL && PeoSplitFitsBitfield(sp, 65535u);
}

inline bool PeoTryLaunchVcopyDb48(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp,
    bool xzA32, int64_t db, int64_t sb, int64_t pd, int64_t maxRpc, int64_t totalMask, int32_t& status)
{
    if (!PeoFitsVcopyDb48(ctx, sp, xzA32, db, sb, pd, maxRpc, totalMask)) {
        return false;
    }
    const uint64_t cfg0 = static_cast<uint64_t>(ctx.L) |
                          (static_cast<uint64_t>(ctx.P) << 13) |
                          (static_cast<uint64_t>(db) << 26) |
                          (static_cast<uint64_t>(sb) << 33) |
                          (static_cast<uint64_t>(sp.tBase) << 40) |
                          (static_cast<uint64_t>(sp.tRem) << 56);
    const uint64_t cfg1 = PeoPackMaskCfg1(totalMask, sp.mBase, sp.mRem);
    status = PeoToAclStatus(aclrtlaunch_patch_aligned_vcopy_oneshot_db48(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg0, cfg1));
    return true;
}

inline bool PeoFitsVcopyDb2(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp,
    bool xzA32, int64_t db, int64_t sb, int64_t pd, int64_t totalMask)
{
    if (!xzA32 || db != 2 || sb > 31 || (ctx.L >> 3) > 255 || (pd >> 3) > 255) {
        return false;
    }
    if (ctx.L > 8128LL || pd > 15808LL || ctx.P > 988LL) {
        return false;
    }
    return totalMask > 1024LL && totalMask < (1LL << 28) && PeoSplitFitsBitfield(sp, 65535u);
}

inline int64_t PeoCalcDb2FirstChunk(int64_t maxRpc, int64_t K)
{
    if (maxRpc <= K) {
        return 0;
    }
    const int64_t safeK = (K > 0) ? K : 1;
    const int64_t r0 = maxRpc % safeK;
    if (r0 >= 3 && r0 <= (K / 2) && r0 <= 15) {
        return r0;
    }
    int64_t kFirst = (K >= 16) ? 8 : ((K / 2) > 0 ? (K / 2) : 1);
    return (kFirst > 15) ? 15 : kFirst;
}

inline bool PeoTryLaunchVcopyStreamDb2(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp,
    bool xzA32, int64_t db, int64_t sb, int64_t pd, int64_t maxRpc, int64_t totalMask, int32_t& status)
{
    if (!PeoFitsVcopyDb2(ctx, sp, xzA32, db, sb, pd, totalMask)) {
        return false;
    }
    const int64_t kIn = 8128LL / ctx.L;
    const int64_t safePd = (pd > 0) ? pd : 1;
    const int64_t kOut = 15808LL / safePd;
    int64_t K = (kIn < kOut) ? kIn : kOut;
    if (K > 255LL) {
        K = 255LL;
    }
    if (K > maxRpc) {
        K = maxRpc;
    }
    if (K < 1LL) {
        K = 1LL;
    }
    const int64_t kFirstCfg = PeoCalcDb2FirstChunk(maxRpc, K);
    const uint64_t cfg0 = static_cast<uint64_t>(ctx.L) |
                          (static_cast<uint64_t>(ctx.P) << 13) |
                          (static_cast<uint64_t>(sb) << 23) |
                          (static_cast<uint64_t>(K) << 28) |
                          (static_cast<uint64_t>(sp.tBase) << 36) |
                          (static_cast<uint64_t>(sp.tRem) << 52) |
                          (static_cast<uint64_t>(kFirstCfg) << 60);
    const uint64_t cfg1 = PeoPackMaskCfg1(totalMask, sp.mBase, sp.mRem);
    status = PeoToAclStatus(aclrtlaunch_patch_aligned_vcopy_stream_db2(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg0, cfg1));
    return true;
}

inline int32_t PeoDispatchAlignedVcopyMultirow(
    const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask, int64_t pd)
{
    const bool xzA32 = (((ctx.xAddr | ctx.zAddr) & 31ULL) == 0ULL);
    const PeoSplitInfo sp = PeoBuildSplit(static_cast<uint64_t>(ctx.R), totalZBytes, totalMask, ctx.availCores);
    const int64_t maxRpc = static_cast<int64_t>(sp.tBase + (sp.tRem > 0u ? 1u : 0u));
    const int64_t db = ctx.D >> 3;
    const int64_t sb = ctx.S >> 3;
    int32_t status = ACL_SUCCESS;
    if (PeoTryLaunchVcopyDb48(ctx, sp, xzA32, db, sb, pd, maxRpc, totalMask, status)) {
        return status;
    }
    if (PeoTryLaunchVcopyStreamDb2(ctx, sp, xzA32, db, sb, pd, maxRpc, totalMask, status)) {
        return status;
    }
    const int64_t safeL = (ctx.L > 0) ? ctx.L : 1;
    const int64_t safePd = (pd > 0) ? pd : 1;
    const int64_t kIn = kPeoVcInMaxElems / safeL;
    const int64_t kOut = kPeoVcOutMaxElems / safePd;
    int64_t K = (kIn < kOut) ? kIn : kOut;
    if (K > maxRpc) {
        K = maxRpc;
    }
    const int64_t rowOutB = pd * 4LL;
    if (maxRpc >= 4 && K > (maxRpc + 1) / 2 && (K * rowOutB) > 32768LL) {
        K = (maxRpc + 1) / 2;
    }
    if (K < 1) {
        K = 1;
    }
    return PeoToAclStatus(aclrtlaunch_patch_aligned_vcopy_multirow(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
        static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.P), static_cast<uint32_t>(ctx.D),
        static_cast<uint32_t>(ctx.S), static_cast<uint32_t>(K), sp.tBase, sp.tRem, sp.mBase, sp.mRem));
}

inline int32_t PeoDispatchAlignedVcopySubrow(const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask)
{
    const int64_t tpIn = (kPeoVcInMaxElems >= ctx.D) ? ((kPeoVcInMaxElems - ctx.D) / ctx.S + 1) : 1;
    const int64_t tpOut = kPeoVcOutMaxElems / ctx.D;
    int64_t tileP = (tpIn < tpOut) ? tpIn : tpOut;
    if (tileP > 2040LL) {
        tileP = 2040LL;
    }
    if (tileP > ctx.P) {
        tileP = ctx.P;
    }
    if (tileP < 1) {
        tileP = 1;
    }
    const int64_t chunks = (ctx.P + tileP - 1) / tileP;
    const PeoSplitInfo sp = PeoBuildSplit(static_cast<uint64_t>(ctx.R * chunks), totalZBytes, totalMask, ctx.availCores);
    return PeoToAclStatus(aclrtlaunch_patch_aligned_vcopy_subrow(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
        static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.P), static_cast<uint32_t>(ctx.D),
        static_cast<uint32_t>(ctx.S), static_cast<uint32_t>(tileP), static_cast<uint32_t>(chunks),
        sp.tBase, sp.tRem, sp.mBase, sp.mRem));
}

inline int32_t PeoDispatchAlignedVcopy(const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask)
{
    const int64_t pd = ctx.P * ctx.D;
    if ((ctx.L & 7LL) == 0LL && ctx.L <= kPeoVcInMaxElems && pd <= kPeoVcOutMaxElems) {
        return PeoDispatchAlignedVcopyMultirow(ctx, totalZBytes, totalMask, pd);
    }
    return PeoDispatchAlignedVcopySubrow(ctx, totalZBytes, totalMask);
}

inline bool PeoTinyGatherBaseFits(const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask)
{
    return totalZBytes <= 8192LL && (ctx.R * ctx.L) <= 8192LL &&
           ctx.R <= 4095LL && ctx.S <= 1023LL && totalMask <= 2048LL;
}

inline bool PeoTryDispatchGatherTiny(
    const PeoLaunchCtx& ctx, int64_t totalZElems, int64_t totalZBytes, int64_t totalMask,
    int64_t pd, int32_t& status)
{
    if (totalZElems <= 64LL && (ctx.R * ctx.L) <= 1024LL && totalMask <= 64LL) {
        status = PeoToAclStatus(aclrtlaunch_patch_gather_tiny_micro(
            1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
            static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.P),
            static_cast<uint32_t>(ctx.D), static_cast<uint32_t>(ctx.S)));
        return true;
    }
    if (!PeoTinyGatherBaseFits(ctx, totalZBytes, totalMask)) {
        return false;
    }
    const uint64_t commonCfg = static_cast<uint64_t>(ctx.R) |
                               (static_cast<uint64_t>(ctx.L) << 12) |
                               (static_cast<uint64_t>(ctx.P) << 25);
    if (ctx.D == 8LL && ctx.P <= 64LL) {
        status = PeoToAclStatus(aclrtlaunch_patch_gather_tiny_d8_p64(
            1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, commonCfg | (static_cast<uint64_t>(ctx.S) << 33)));
        return true;
    }
    if ((ctx.D & 7LL) == 0LL && ctx.P <= 4095LL) {
        const uint64_t cfg = commonCfg | (static_cast<uint64_t>(ctx.D >> 3) << 37) |
                             (static_cast<uint64_t>(ctx.S) << 44);
        status = PeoToAclStatus(aclrtlaunch_patch_gather_tiny_d8(1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg));
        return true;
    }
    if ((pd & 7LL) == 0LL && pd <= 256LL && ctx.P <= 1023LL && ctx.D <= 1023LL) {
        const uint64_t cfg = commonCfg | (static_cast<uint64_t>(ctx.D) << 35) |
                             (static_cast<uint64_t>(ctx.S) << 45);
        status = PeoToAclStatus(aclrtlaunch_patch_gather_tiny_pd8(1u, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg));
        return true;
    }
    return false;
}

inline bool PeoFitsGatherD8Oneshot(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp, int64_t pd, int64_t maxRpc, int64_t totalMask)
{
    if (ctx.D != 8LL || ctx.P > 64LL || ctx.S > 1023LL) {
        return false;
    }
    if (totalMask <= 1024LL || totalMask >= (1LL << 28)) {
        return false;
    }
    return maxRpc * ctx.L <= 16000LL && maxRpc * pd <= 22272LL && PeoSplitFitsBitfield(sp, 8191u);
}

inline bool PeoTryLaunchGatherD8GroupedP64(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp, int64_t pd, int64_t totalMask, int32_t& status)
{
    const uint32_t groupShift = 2u + static_cast<uint32_t>(ctx.P & 1LL);
    const uint32_t groupRows = 1u << groupShift;
    if (ctx.R < static_cast<int64_t>(sp.blocks) * groupRows || sp.blocks > 256u) {
        return false;
    }
    const uint64_t groups = (static_cast<uint64_t>(ctx.R) + groupRows - 1u) >> groupShift;
    uint32_t groupBase = 0u;
    uint32_t groupRem = 0u;
    PeoDivModU64(groups, sp.blocks, groupBase, groupRem);
    const int64_t groupedMaxRows = static_cast<int64_t>(groupBase + (groupRem > 0u ? 1u : 0u)) << groupShift;
    if (groupBase > 8191u || groupedMaxRows * ctx.L > 16000LL || groupedMaxRows * pd > 22272LL) {
        return false;
    }
    const uint32_t paddingRows = static_cast<uint32_t>((groups << groupShift) - ctx.R);
    const uint64_t cfg0 = static_cast<uint64_t>(ctx.L) |
                          (static_cast<uint64_t>(ctx.P) << 13) |
                          (static_cast<uint64_t>(ctx.S) << 21) |
                          (static_cast<uint64_t>(groupBase) << 31) |
                          (static_cast<uint64_t>(groupRem) << 44) |
                          (static_cast<uint64_t>(paddingRows) << 52) |
                          (static_cast<uint64_t>(sp.blocks - 1u) << 56);
    const uint64_t cfg1 = PeoPackMaskCfg1(totalMask, sp.mBase, sp.mRem);
    status = PeoToAclStatus(aclrtlaunch_patch_gather_d8_grouped_p64(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg0, cfg1));
    return true;
}

inline bool PeoTryLaunchGatherD8P64(
    const PeoLaunchCtx& ctx, const PeoSplitInfo& sp, int64_t pd, int64_t maxRpc, int64_t totalMask, int32_t& status)
{
    if (!PeoFitsGatherD8Oneshot(ctx, sp, pd, maxRpc, totalMask)) {
        return false;
    }
    if (PeoTryLaunchGatherD8GroupedP64(ctx, sp, pd, totalMask, status)) {
        return true;
    }
    const uint64_t cfg0 = static_cast<uint64_t>(ctx.L) |
                          (static_cast<uint64_t>(ctx.P) << 13) |
                          (static_cast<uint64_t>(ctx.S) << 21) |
                          (static_cast<uint64_t>(sp.tBase) << 31) |
                          (static_cast<uint64_t>(sp.tRem) << 44);
    const uint64_t cfg1 = PeoPackMaskCfg1(totalMask, sp.mBase, sp.mRem);
    status = PeoToAclStatus(aclrtlaunch_patch_gather_d8_oneshot_p64(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, cfg0, cfg1));
    return true;
}

inline int32_t PeoDispatchGatherMultirow(
    const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask, int64_t pd)
{
    const PeoSplitInfo sp = PeoBuildSplit(static_cast<uint64_t>(ctx.R), totalZBytes, totalMask, ctx.availCores);
    const int64_t maxRpc = static_cast<int64_t>(sp.tBase + (sp.tRem > 0u ? 1u : 0u));
    int32_t status = ACL_SUCCESS;
    if (PeoTryLaunchGatherD8P64(ctx, sp, pd, maxRpc, totalMask, status)) {
        return status;
    }
    const int64_t safeL = (ctx.L > 0) ? ctx.L : 1;
    const int64_t safePd = (pd > 0) ? pd : 1;
    const int64_t kIn = 8192LL / safeL;
    const int64_t kOut = 8128LL / safePd;
    int64_t K = (kIn < kOut) ? kIn : kOut;
    while (K > 1 && (((K * pd + 63LL) & ~63LL) > 8192LL)) {
        --K;
    }
    if (K > maxRpc) {
        K = maxRpc;
    }
    if ((ctx.D & 7LL) == 0LL && maxRpc >= 4) {
        const int64_t kPipe = (maxRpc + 3) / 4;
        if (kPipe < K && (kPipe * pd * 4LL) >= 4096LL) {
            K = kPipe;
        }
    }
    if (K < 1) {
        K = 1;
    }
    if ((ctx.D & 7LL) == 0LL) {
        return PeoToAclStatus(aclrtlaunch_patch_gather_d8_multirow(
            sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
            static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.P), static_cast<uint32_t>(ctx.D),
            static_cast<uint32_t>(ctx.S), static_cast<uint32_t>(K), sp.tBase, sp.tRem, sp.mBase, sp.mRem));
    }
    const float invPD = static_cast<float>((1.0 + 2e-7) / static_cast<double>(pd));
    const float invD = static_cast<float>((1.0 + 2e-7) / static_cast<double>(ctx.D));
    return PeoToAclStatus(aclrtlaunch_patch_gather_general(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
        static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.P), static_cast<uint32_t>(ctx.D),
        static_cast<uint32_t>(ctx.S), static_cast<uint32_t>(K), 1u, sp.tBase, sp.tRem,
        sp.mBase, sp.mRem, invPD, invD));
}

inline int32_t PeoDispatchGatherSubrow(
    const PeoLaunchCtx& ctx, int64_t totalZBytes, int64_t totalMask, int64_t pd)
{
    const int64_t tpIn = (8192LL >= ctx.D) ? ((8192LL - ctx.D) / ctx.S + 1) : 1;
    const int64_t tpOut = 8128LL / ctx.D;
    int64_t tileP = (tpIn < tpOut) ? tpIn : tpOut;
    while (tileP > 1 && (((tileP * ctx.D + 63LL) & ~63LL) > 8192LL)) {
        --tileP;
    }
    if (tileP > ctx.P) {
        tileP = ctx.P;
    }
    if (tileP < 1) {
        tileP = 1;
    }
    const int64_t chunks = (ctx.P + tileP - 1) / tileP;
    const PeoSplitInfo sp = PeoBuildSplit(static_cast<uint64_t>(ctx.R * chunks), totalZBytes, totalMask, ctx.availCores);
    const float invPD = static_cast<float>((1.0 + 2e-7) / static_cast<double>(pd));
    const float invD = static_cast<float>((1.0 + 2e-7) / static_cast<double>(ctx.D));
    return PeoToAclStatus(aclrtlaunch_patch_gather_general(
        sp.blocks, ctx.stream, ctx.x, ctx.z, ctx.padMask, static_cast<uint32_t>(ctx.R),
        static_cast<uint32_t>(ctx.L), static_cast<uint32_t>(ctx.P), static_cast<uint32_t>(ctx.D),
        static_cast<uint32_t>(ctx.S), static_cast<uint32_t>(tileP), static_cast<uint32_t>(chunks),
        sp.tBase, sp.tRem, sp.mBase, sp.mRem, invPD, invD));
}

inline int32_t PeoDispatchGather(
    const PeoLaunchCtx& ctx, int64_t totalZElems, int64_t totalZBytes, int64_t totalMask)
{
    const int64_t pd = ctx.P * ctx.D;
    int32_t status = ACL_SUCCESS;
    if (PeoTryDispatchGatherTiny(ctx, totalZElems, totalZBytes, totalMask, pd, status)) {
        return status;
    }
    if (ctx.L <= 8192LL && (((pd + 63LL) & ~63LL) <= 8192LL)) {
        return PeoDispatchGatherMultirow(ctx, totalZBytes, totalMask, pd);
    }
    return PeoDispatchGatherSubrow(ctx, totalZBytes, totalMask, pd);
}

}  // namespace

extern "C" int32_t aclnnPatchEmbedOverlap(
    void* x, void* z, void* padMask,
    int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, const char* pad,
    int64_t availableCoreNum, void* stream)
{
    PeoLaunchCtx ctx{};
    if (!PeoValidateAndBuildCtx(
            x, z, padMask, batch, channels, seqLen, patchLen, stride, pad, availableCoreNum, stream, ctx)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (ctx.L < ctx.D) {
        return PeoDispatchShortPad(ctx);
    }
    const int64_t totalZElems = ctx.R * ctx.P * ctx.D;
    const int64_t totalZBytes = totalZElems * 4LL;
    const int64_t totalMask = ctx.R * ctx.P;
    if (ctx.S == ctx.D && (ctx.L % ctx.D == 0)) {
        return PeoDispatchCopy1d(ctx, totalZBytes, totalMask);
    }
    if ((ctx.D & 7LL) == 0LL && (ctx.S & 7LL) == 0LL) {
        return PeoDispatchAlignedVcopy(ctx, totalZBytes, totalMask);
    }
    return PeoDispatchGather(ctx, totalZElems, totalZBytes, totalMask);
}
