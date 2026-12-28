/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sgemm_fp16_cube_host.h"

#include <cmath>
#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_sgemm_1x1x1_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, float sa, float sb, float sc);
uint32_t aclrtlaunch_sgemm_k1_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, uint64_t p0, uint64_t p1);
uint32_t aclrtlaunch_sgemm_tiny_lean_nn_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, uint64_t p0, uint64_t p1);
uint32_t aclrtlaunch_sgemm_tiny_cube_ehi_v21_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_lean_k2_db_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_lean_1shot_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_atomic_sk_ehi_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_priv_fast_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_coop_kslice_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_super_clean_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_super_general_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_general_mix_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_tiny_1blk64_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_tiny_mix11_ehi_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_narrow_ehi_4slot_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_priv_k64_db_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_narrow_coop_mix11_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_coop_512_mix11_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_coop_1024_s3_mix11_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
uint32_t aclrtlaunch_sgemm_splitk_16_mix11_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* ws, uint64_t p0, uint64_t p1, uint64_t p2);
}

namespace sgemm_host {

constexpr uint32_t MAX_CLUSTERS = 32u;
constexpr uint64_t WS_TOTAL_BYTES = 24ULL * 1024ULL * 1024ULL + 16384ULL;
constexpr uint64_t PRIV_WS_CAP_BYTES = 8912896ULL;

using SgemmWsLaunchFn = uint32_t (*)(
    uint32_t, aclrtStream, void*, void*, void*, void*, uint64_t, uint64_t, uint64_t);

struct SgemmDispatchCtx {
    void* a;
    void* b;
    void* c;
    aclrtStream stream;
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t mPad;
    uint32_t nPad;
    uint32_t kPad;
    uint32_t mBlks;
    uint32_t nBlks;
    uint32_t kBlks;
    uint32_t maxCores;
    uint32_t vecCores;
    uint32_t baseFlags;
    int64_t scaleSum;
    bool transposeA;
    bool transposeB;
    bool aligned32;
    float saF;
    float sbF;
    float scF;
    uint64_t p0Base;
};

struct SgemmPrivBest {
    uint64_t score = ~0ULL;
    uint32_t ms = 0u;
    uint32_t ns = 0u;
    uint32_t sk = 1u;
    uint32_t tk = 0u;
    uint32_t wsCl = 0u;
    uint32_t blks = 0u;
    uint32_t extraFlags = 0u;
};

struct SgemmCoopBest {
    uint64_t score = ~0ULL;
    uint32_t bw = 1u;
    uint32_t nwSize = 0u;
    uint32_t ms = 1u;
    uint32_t ns = 1u;
    uint32_t sk = 1u;
    uint32_t blks = 1u;
};

struct SgemmCoopWaveInfo {
    uint32_t nwBlks;
    uint32_t nwSize;
    uint32_t minNS;
    uint32_t bw;
    uint32_t numWaves;
    uint32_t budget;
    bool allowSK;
};

struct SgemmMixPlan {
    bool candPadB16;
    bool candPadAK;
    bool candPadBK;
    bool cleanContig;
    bool useKStripe;
    uint64_t aOneElems;
    uint64_t bOneElems;
    uint64_t oneBatchBytes;
    uint32_t batchChunk;
    uint32_t kStripe;
    uint32_t effB;
    uint32_t flags;
};

inline uint64_t SgemmAlign512(uint64_t v)
{
    return (v + 511ULL) & ~511ULL;
}

inline uint64_t SgemmPlaneAlign(uint64_t elems)
{
    return (elems * 2ULL + 1023ULL) & ~511ULL;
}

inline uint32_t SgemmMinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

inline uint32_t SgemmMaxU32(uint32_t a, uint32_t b)
{
    return (a > b) ? a : b;
}

inline uint32_t SgemmClampU32(uint32_t v, uint32_t lo, uint32_t hi)
{
    return SgemmMinU32(SgemmMaxU32(v, lo), hi);
}

inline uint64_t SgemmMaxU64(uint64_t a, uint64_t b)
{
    return (a > b) ? a : b;
}

inline bool SgemmInRangeI64(int64_t v, int64_t lo, int64_t hi)
{
    return v >= lo && v <= hi;
}

inline bool SgemmInRangeU32(uint32_t v, uint32_t lo, uint32_t hi)
{
    return v >= lo && v <= hi;
}

inline bool SgemmIsNNAligned(const SgemmDispatchCtx& ctx)
{
    return !ctx.transposeA && !ctx.transposeB && ctx.aligned32;
}

inline uint64_t PackP0(uint32_t b, uint32_t m, uint32_t n, uint32_t k, uint32_t saE, uint32_t sbE)
{
    return (static_cast<uint64_t>(m) & 0x1FFFULL)
        | ((static_cast<uint64_t>(n) & 0x1FFFULL) << 13)
        | ((static_cast<uint64_t>(k) & 0x1FFFULL) << 26)
        | ((static_cast<uint64_t>(b) & 0x3FULL) << 39)
        | ((static_cast<uint64_t>(saE) & 0xFULL) << 45)
        | ((static_cast<uint64_t>(sbE) & 0xFULL) << 49);
}

inline uint64_t PackTinyP1(uint32_t mTiles, uint32_t nTiles, uint32_t flags)
{
    return (static_cast<uint64_t>(mTiles) & 0xFFFFULL)
        | ((static_cast<uint64_t>(nTiles) & 0xFFFFULL) << 16)
        | (static_cast<uint64_t>(flags) << 32);
}

inline uint64_t PackPrivP1(uint32_t mStrips, uint32_t nStrips, uint32_t splitK, uint32_t tk, uint32_t flags)
{
    return (static_cast<uint64_t>(mStrips) & 0xFFULL)
        | ((static_cast<uint64_t>(nStrips) & 0xFFULL) << 8)
        | ((static_cast<uint64_t>(splitK) & 0xFFULL) << 16)
        | ((static_cast<uint64_t>(tk) & 0xFFFFULL) << 24)
        | ((static_cast<uint64_t>(flags) & 0xFFFFFFULL) << 40);
}

inline uint64_t PackCoopP1(
    uint32_t bWave, uint32_t mStrips, uint32_t nStrips, uint32_t splitK,
    uint32_t nWaveSize, uint32_t kSlice, uint32_t tkL1)
{
    return (static_cast<uint64_t>(bWave) & 0x3FULL)
        | ((static_cast<uint64_t>(mStrips) & 0x3FULL) << 6)
        | ((static_cast<uint64_t>(nStrips) & 0x3FULL) << 12)
        | ((static_cast<uint64_t>(splitK) & 0x3FULL) << 18)
        | ((static_cast<uint64_t>(nWaveSize) & 0x1FFFULL) << 24)
        | ((static_cast<uint64_t>(kSlice) & 0x1FFFULL) << 37)
        | ((static_cast<uint64_t>(tkL1) & 0x3FFFULL) << 50);
}

inline uint64_t PackMixP1(
    uint32_t tm, uint32_t tn, uint32_t tk, uint32_t mTiles, uint32_t nTiles, uint32_t batchChunk, uint32_t splitK)
{
    return (static_cast<uint64_t>(tm) & 0x1FFULL)
        | ((static_cast<uint64_t>(tn) & 0x1FFULL) << 9)
        | ((static_cast<uint64_t>(tk) & 0x1FFULL) << 18)
        | ((static_cast<uint64_t>(mTiles) & 0x3FFULL) << 27)
        | ((static_cast<uint64_t>(nTiles) & 0x3FFULL) << 37)
        | ((static_cast<uint64_t>(batchChunk) & 0x3FULL) << 47)
        | ((static_cast<uint64_t>(splitK) & 0x3FULL) << 53);
}

inline uint64_t PackMixP2(uint32_t kStripe, uint32_t flags)
{
    return (static_cast<uint64_t>(kStripe) & 0xFFFFULL) | (static_cast<uint64_t>(flags) << 16);
}

inline uint32_t NextPow2Tile(uint32_t v)
{
    if (v <= 16u) {
        return 16u;
    }
    if (v <= 32u) {
        return 32u;
    }
    if (v <= 64u) {
        return 64u;
    }
    return 128u;
}

inline uint64_t EvalTileLoad(
    uint32_t m32, uint32_t n32, uint32_t effB, uint32_t maxCores, uint32_t curTm, uint32_t curTn)
{
    if (curTm == 0u || curTn == 0u || maxCores == 0u) {
        return 0ULL;
    }
    const uint32_t mt = (m32 + curTm - 1u) / curTm;
    const uint32_t nt = (n32 + curTn - 1u) / curTn;
    const uint32_t tot = effB * mt * nt;
    const uint32_t maxPerCore = (tot + maxCores - 1u) / maxCores;
    return static_cast<uint64_t>(maxPerCore) * static_cast<uint64_t>(curTm) * static_cast<uint64_t>(curTn);
}

inline uint64_t CalcMixWsBytes(
    const SgemmDispatchCtx& ctx, const SgemmMixPlan& plan,
    uint32_t blocks, uint32_t tm, uint32_t tn, bool useStreamK, uint32_t splitK)
{
    if (!plan.useKStripe) {
        const uint64_t aPlane = SgemmPlaneAlign(static_cast<uint64_t>(plan.batchChunk) * plan.aOneElems);
        const uint64_t bPlane = SgemmPlaneAlign(static_cast<uint64_t>(plan.batchChunk) * plan.bOneElems);
        uint64_t total = 2ULL * (aPlane + bPlane);
        if (splitK > 1u) {
            const uint64_t cBytes = SgemmAlign512(static_cast<uint64_t>(plan.batchChunk) * ctx.m * ctx.n * 4ULL);
            return total + static_cast<uint64_t>(splitK) * cBytes;
        }
        if (useStreamK) {
            total += SgemmAlign512(static_cast<uint64_t>(blocks) * 2ULL * tm * tn * 4ULL);
        }
        return total;
    }
    const uint32_t ksPad = (plan.kStripe + 15u) & ~15u;
    const uint32_t aRowsPad = ctx.transposeA ? ksPad : ctx.m;
    const uint32_t aColsPad = ctx.transposeA ? ctx.mPad : ksPad;
    const uint32_t bRowsPad = ctx.transposeB ? ctx.n : ksPad;
    const uint32_t bColsPad = ctx.transposeB ? ksPad : ctx.nPad;
    const uint64_t aPlane = SgemmPlaneAlign(static_cast<uint64_t>(aRowsPad) * aColsPad);
    const uint64_t bPlane = SgemmPlaneAlign(static_cast<uint64_t>(bRowsPad) * bColsPad);
    return 2ULL * (aPlane + bPlane);
}

struct ScopedScratchWorkspace {
    void* raw = nullptr;
    void* aligned = nullptr;
    aclrtStream stream = nullptr;

    ScopedScratchWorkspace(size_t needBytes, aclrtStream s) : stream(s)
    {
        const size_t allocNeed = needBytes + 512ULL;
        if (aclrtMalloc(&raw, allocNeed, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            raw = nullptr;
            aligned = nullptr;
            return;
        }
        const uintptr_t addr = (reinterpret_cast<uintptr_t>(raw) + 511u) & ~static_cast<uintptr_t>(511u);
        aligned = reinterpret_cast<void*>(addr);
    }

    ~ScopedScratchWorkspace()
    {
        if (raw != nullptr) {
            if (stream != nullptr) {
                (void)aclrtSynchronizeStream(stream);
            }
            (void)aclrtFree(raw);
        }
    }

    ScopedScratchWorkspace(const ScopedScratchWorkspace&) = delete;
    ScopedScratchWorkspace& operator=(const ScopedScratchWorkspace&) = delete;
};

static int32_t SgemmRunWsKernel(
    const SgemmDispatchCtx& ctx, SgemmWsLaunchFn fn, uint32_t blocks,
    uint64_t needWs, uint64_t p1, uint64_t p2)
{
    ScopedScratchWorkspace ws(static_cast<size_t>(needWs), ctx.stream);
    if (!ws.aligned) {
        return ACL_ERROR_BAD_ALLOC;
    }
    const uint32_t rc = fn(blocks, ctx.stream, ctx.a, ctx.b, ctx.c, ws.aligned, ctx.p0Base, p1, p2);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

static uint32_t SgemmQueryVecCoresCached(int64_t availCubeCores)
{
    static uint32_t cached = 0u;
    if (cached > 0u) {
        return cached;
    }
    int32_t dev = 0;
    int64_t vc = 0;
    if (aclrtGetDevice(&dev) == ACL_SUCCESS &&
        aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vc) == ACL_SUCCESS && vc > 0) {
        uint32_t v32 = static_cast<uint32_t>(vc);
        cached = (v32 > 40u) ? 40u : v32;
        return cached;
    }
    uint32_t fb = static_cast<uint32_t>(availCubeCores * 2LL);
    if (fb > 40u) {
        fb = 40u;
    }
    cached = (fb < 1u) ? 1u : fb;
    return cached;
}

static bool SgemmValidateParams(
    void* a, void* b, void* c, void* stream,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t sA, int64_t sB, int64_t availCores)
{
    const bool ptrOk = (a != nullptr) && (b != nullptr) && (c != nullptr) && (stream != nullptr);
    const bool attrOk = (availCores >= 1) && SgemmInRangeI64(sA, 0, 11) && SgemmInRangeI64(sB, 0, 11);
    const bool dimOk = SgemmInRangeI64(batch, 1, 32) && SgemmInRangeI64(m, 1, 4096) &&
        SgemmInRangeI64(n, 1, 4096) && SgemmInRangeI64(k, 1, 4096);
    if (!ptrOk || !attrOk || !dimOk) {
        return false;
    }
    const int64_t outElems = batch * m * n;
    const int64_t totalElems = batch * m * k + batch * k * n + outElems;
    return (outElems <= (1LL << 28)) && (totalElems <= 3LL * (1LL << 28));
}

static SgemmDispatchCtx SgemmBuildCtx(
    void* a, void* b, void* c, void* stream,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t sA, int64_t sB, bool transposeA, bool transposeB, int64_t availCores)
{
    SgemmDispatchCtx ctx{};
    ctx.a = a;
    ctx.b = b;
    ctx.c = c;
    ctx.stream = reinterpret_cast<aclrtStream>(stream);
    uint32_t maxCores = static_cast<uint32_t>(availCores);
    if (maxCores > MAX_CLUSTERS) {
        maxCores = MAX_CLUSTERS;
    }
    ctx.maxCores = (maxCores > 20u) ? 20u : maxCores;
    ctx.vecCores = SgemmQueryVecCoresCached(availCores);
    ctx.batch = static_cast<uint32_t>(batch);
    ctx.m = static_cast<uint32_t>(m);
    ctx.n = static_cast<uint32_t>(n);
    ctx.k = static_cast<uint32_t>(k);
    ctx.mPad = (ctx.m + 15u) & ~15u;
    ctx.nPad = (ctx.n + 15u) & ~15u;
    ctx.kPad = (ctx.k + 15u) & ~15u;
    ctx.mBlks = ctx.mPad >> 4;
    ctx.nBlks = ctx.nPad >> 4;
    ctx.kBlks = ctx.kPad >> 4;
    ctx.transposeA = transposeA;
    ctx.transposeB = transposeB;
    ctx.scaleSum = sA + sB;
    ctx.aligned32 = ((reinterpret_cast<uintptr_t>(a) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(c) & 31u) == 0u);
    ctx.baseFlags = (transposeA ? 1u : 0u) | (transposeB ? 2u : 0u) |
        (sA != 0 ? 4u : 0u) | (sB != 0 ? 8u : 0u) | (ctx.scaleSum != 0 ? 16u : 0u);
    ctx.saF = static_cast<float>(1u << sA);
    ctx.sbF = static_cast<float>(1u << sB);
    ctx.scF = std::ldexp(1.0f, -static_cast<int>(ctx.scaleSum));
    ctx.p0Base = PackP0(ctx.batch, ctx.m, ctx.n, ctx.k, static_cast<uint32_t>(sA), static_cast<uint32_t>(sB));
    return ctx;
}

static bool SgemmTryScalar1x1(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.batch != 1u || ctx.m != 1u || ctx.n != 1u || ctx.k != 1u) {
        return false;
    }
    const uint32_t rc = aclrtlaunch_sgemm_1x1x1_kernel(1u, ctx.stream, ctx.a, ctx.b, ctx.c, ctx.saF, ctx.sbF, ctx.scF);
    outRc = rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
    return true;
}

static bool SgemmTryK1(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.k != 1u || ctx.n > 2048u) {
        return false;
    }
    const uint64_t outElems = static_cast<uint64_t>(ctx.batch) * ctx.m * ctx.n;
    const uint32_t byOut = static_cast<uint32_t>((outElems + 127ULL) / 128ULL);
    const uint32_t byRows = ctx.batch * ctx.m;
    uint32_t blocks = (byOut < byRows) ? byOut : byRows;
    const uint32_t k1Cap = (ctx.vecCores < 8u) ? ctx.vecCores : 8u;
    if (blocks > k1Cap) {
        blocks = k1Cap;
    }
    if (blocks < 1u) {
        blocks = 1u;
    }
    const uint32_t rc = aclrtlaunch_sgemm_k1_kernel(
        blocks, ctx.stream, ctx.a, ctx.b, ctx.c, ctx.p0Base, PackTinyP1(0u, 0u, ctx.baseFlags));
    outRc = rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
    return true;
}

static bool SgemmTryTiny1Blk64(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.transposeA || ctx.transposeB || !ctx.aligned32) {
        return false;
    }
    if (ctx.batch != 1u || ctx.m != 64u || ctx.n != 64u || ctx.k != 64u) {
        return false;
    }
    const uint64_t wsCl = 4ULL * SgemmAlign512(64ULL * 64ULL * 2ULL);
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_tiny_1blk64_kernel, 1u, wsCl,
        PackPrivP1(1u, 1u, 1u, 64u, ctx.baseFlags), wsCl);
    return true;
}

static bool SgemmIsTinyCubeEligible(const SgemmDispatchCtx& ctx, uint32_t dimLim, uint64_t areaLim)
{
    if (!ctx.aligned32 || ctx.batch < 1u || ctx.batch > ctx.maxCores || ctx.batch > 16u) {
        return false;
    }
    if (ctx.m < 16u || ctx.m > dimLim || ctx.n < 16u || ctx.n > dimLim || ctx.k < 16u || ctx.k > dimLim) {
        return false;
    }
    if (((ctx.m | ctx.n | ctx.k) & 15u) != 0u) {
        return false;
    }
    const uint64_t mk = static_cast<uint64_t>(ctx.m) * ctx.k;
    const uint64_t kn = static_cast<uint64_t>(ctx.k) * ctx.n;
    const uint64_t mn = static_cast<uint64_t>(ctx.m) * ctx.n;
    return mk <= areaLim && kn <= areaLim && mn <= areaLim && (mn * ctx.k) >= 16384ULL;
}

static bool SgemmTryTinyMix11Ehi(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (!SgemmIsTinyCubeEligible(ctx, 64u, 4096ULL)) {
        return false;
    }
    const uint64_t aPl = SgemmAlign512(static_cast<uint64_t>(ctx.m) * ctx.k * 2ULL);
    const uint64_t bPl = SgemmAlign512(static_cast<uint64_t>(ctx.k) * ctx.n * 2ULL);
    const uint64_t wsCl = 2ULL * (aPl + bPl);
    const uint64_t needWs = static_cast<uint64_t>(ctx.batch) * wsCl;
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_tiny_mix11_ehi_kernel, ctx.batch, needWs,
        PackPrivP1(1u, 1u, 1u, ctx.k, ctx.baseFlags), wsCl);
    return true;
}

static bool SgemmTryTinyCubeEhiV21(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (!SgemmIsTinyCubeEligible(ctx, 128u, 8192ULL)) {
        return false;
    }
    uint32_t ms = 1u;
    const bool splitM = !ctx.transposeA && !ctx.transposeB &&
        ctx.batch == 1u && ctx.m >= 64u && ((ctx.m & 31u) == 0u) && (ctx.batch * 2u <= ctx.maxCores);
    if (splitM) {
        const uint32_t mrTry = ctx.m >> 1;
        const uint32_t bExtra = (ctx.n > mrTry) ? (((ctx.k * (ctx.n - mrTry)) / (2u * ctx.n)) & ~3u) : 0u;
        if (((mrTry * ctx.n) & 127u) == 0u && (mrTry * ctx.k + bExtra * ctx.n) <= 8192u) {
            ms = 2u;
        }
    }
    const uint32_t mr = ctx.m / ms;
    const uint32_t blks = ctx.batch * ms;
    const uint64_t aPl = SgemmAlign512(static_cast<uint64_t>(mr) * ctx.k * 2ULL);
    const uint64_t bPl = SgemmAlign512(static_cast<uint64_t>(ctx.k) * ctx.n * 2ULL);
    const uint64_t wsCl = 2ULL * (aPl + bPl);
    const uint64_t needWs = static_cast<uint64_t>(blks) * wsCl;
    if (blks > ctx.maxCores || needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_tiny_cube_ehi_v21_kernel, blks, needWs,
        PackPrivP1(ms, 1u, 1u, ctx.k, ctx.baseFlags), wsCl);
    return true;
}

static void SgemmEvalTinyLeanNt(
    const SgemmDispatchCtx& ctx, uint32_t cpbCap, uint32_t nt,
    uint64_t& bestCost, uint32_t& bestMT, uint32_t& bestNT)
{
    const uint32_t safeNt = (nt > 0u) ? nt : 1u;
    if ((ctx.n % (8u * safeNt)) != 0u) {
        return;
    }
    const uint32_t nc = ctx.n / safeNt;
    uint32_t mtLim = cpbCap / safeNt;
    if (mtLim > ctx.m) {
        mtLim = ctx.m;
    }
    if (mtLim < 1u) {
        mtLim = 1u;
    }
    uint32_t maxR = (ctx.m + mtLim - 1u) / mtLim;
    uint32_t mt = (ctx.m + maxR - 1u) / maxR;
    if (mt < 1u) {
        mt = 1u;
    }
    maxR = (ctx.m + mt - 1u) / mt;
    if (maxR * nc > 256u) {
        return;
    }
    const uint32_t blks = ctx.batch * mt * nt;
    const uint64_t p1 = (static_cast<uint64_t>(nc) + maxR) * 64ULL + static_cast<uint64_t>(nc) * 48ULL;
    const uint64_t p2 = static_cast<uint64_t>(maxR) * nc * 8ULL;
    const uint64_t storePen = (nt > 1u) ? (static_cast<uint64_t>(maxR) * 12ULL) : 0ULL;
    const uint64_t cost = p1 + p2 + storePen + static_cast<uint64_t>(blks) * 18ULL;
    if (cost < bestCost) {
        bestCost = cost;
        bestMT = mt;
        bestNT = nt;
    }
}

static bool SgemmTryTinyLeanNN(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = SgemmIsNNAligned(ctx) && ctx.m <= 64u && ctx.n <= 64u && ctx.k <= 64u &&
        ((ctx.k | ctx.n) & 7u) == 0u &&
        static_cast<uint64_t>(ctx.batch) * ctx.m * ctx.n * ctx.k <= 262144ULL;
    const uint32_t tinyCap = SgemmMinU32(ctx.vecCores, 16u);
    if (!shapeOk || tinyCap < ctx.batch) {
        return false;
    }
    const uint32_t maxCpb = tinyCap / ctx.batch;
    const uint32_t byOut = SgemmMaxU32((ctx.m * ctx.n + 63u) / 64u, 1u);
    const uint32_t cpbCap = SgemmMaxU32((byOut < maxCpb && ctx.m * ctx.n < 256u) ? byOut : maxCpb, 1u);
    uint64_t bestCost = ~0ULL;
    uint32_t bestMT = 0u;
    uint32_t bestNT = 0u;
    for (uint32_t nt = 1u; nt <= 4u && nt <= cpbCap; ++nt) {
        SgemmEvalTinyLeanNt(ctx, cpbCap, nt, bestCost, bestMT, bestNT);
    }
    if (bestMT < 1u || bestNT < 1u) {
        return false;
    }
    const uint32_t blks = ctx.batch * bestMT * bestNT;
    const uint32_t rc = aclrtlaunch_sgemm_tiny_lean_nn_kernel(
        blks, ctx.stream, ctx.a, ctx.b, ctx.c, ctx.p0Base, PackTinyP1(bestMT, bestNT, ctx.baseFlags));
    outRc = rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
    return true;
}

static bool SgemmTryPrivK64Db(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.transposeA || ctx.transposeB || !ctx.aligned32 || ctx.maxCores < 8u) {
        return false;
    }
    if (ctx.batch != 2u || ctx.m != 256u || ctx.n != 256u || ctx.k != 256u) {
        return false;
    }
    const uint64_t wsCl = 16ULL * SgemmAlign512(128ULL * 64ULL * 2ULL);
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_priv_k64_db_kernel, 8u, 8ULL * wsCl,
        PackPrivP1(2u, 2u, 1u, 64u, ctx.baseFlags), wsCl);
    return true;
}

static void SgemmSearchLeanK2Ns(
    const SgemmDispatchCtx& ctx, uint32_t ms, uint32_t mr, uint32_t k2Cap,
    uint32_t& bestMs, uint32_t& bestNs, uint32_t& bestBlks, uint32_t& bestNr)
{
    for (uint32_t ns = 1u; ns <= 4u; ++ns) {
        if ((ctx.n % ns) != 0u) {
            continue;
        }
        const uint32_t nr = ctx.n / ns;
        const uint32_t blks = ctx.batch * ms * ns;
        if (nr < 64u || nr > 128u || (nr & 15u) != 0u || blks < 1u || blks > k2Cap) {
            continue;
        }
        const uint32_t bRows0 = (mr < nr) ? (((128u * (nr - mr)) / (2u * nr)) & ~1u) : 0u;
        const uint32_t aiv0 = mr * 128u + bRows0 * nr;
        const uint32_t aiv1 = (128u - bRows0) * nr;
        if (((aiv0 > aiv1) ? aiv0 : aiv1) > 16384u) {
            continue;
        }
        if (blks > bestBlks || (blks == bestBlks && nr > bestNr)) {
            bestBlks = blks;
            bestMs = ms;
            bestNs = ns;
            bestNr = nr;
        }
    }
}

static bool SgemmTryLeanK2Db(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = SgemmIsNNAligned(ctx) && SgemmInRangeU32(ctx.batch, 1u, 4u) &&
        SgemmInRangeU32(ctx.m, 64u, 256u) && SgemmInRangeU32(ctx.n, 64u, 256u) &&
        SgemmInRangeU32(ctx.k, 129u, 256u) && ((ctx.m | ctx.n | ctx.k) & 15u) == 0u;
    if (!shapeOk) {
        return false;
    }
    const uint32_t k2Cap = SgemmMinU32(ctx.maxCores, 8u);
    uint32_t bestMs = 0u;
    uint32_t bestNs = 0u;
    uint32_t bestBlks = 0u;
    uint32_t bestNr = 0u;
    for (uint32_t ms = 1u; ms <= 4u; ++ms) {
        if ((ctx.m % ms) != 0u) {
            continue;
        }
        const uint32_t mr = ctx.m / ms;
        if (SgemmInRangeU32(mr, 64u, 128u) && (mr & 15u) == 0u) {
            SgemmSearchLeanK2Ns(ctx, ms, mr, k2Cap, bestMs, bestNs, bestBlks, bestNr);
        }
    }
    if (bestBlks < 1u) {
        return false;
    }
    const uint64_t aPl = SgemmAlign512(static_cast<uint64_t>(ctx.m / bestMs) * 128ULL * 2ULL);
    const uint64_t bPl = SgemmAlign512(128ULL * static_cast<uint64_t>(ctx.n / bestNs) * 2ULL);
    const uint64_t wsCl = 4ULL * (aPl + bPl);
    const uint64_t needWs = static_cast<uint64_t>(bestBlks) * wsCl;
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_lean_k2_db_kernel, bestBlks, needWs,
        PackPrivP1(bestMs, bestNs, 1u, 128u, ctx.baseFlags), wsCl);
    return true;
}

static bool SgemmTryLean1Shot(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = !ctx.transposeA && !ctx.transposeB && ctx.batch == 1u &&
        SgemmInRangeU32(ctx.m, 64u, 256u) && SgemmInRangeU32(ctx.n, 64u, 256u) &&
        SgemmInRangeU32(ctx.k, 64u, 256u) && ((ctx.m | ctx.n | ctx.k) & 15u) == 0u;
    if (!shapeOk) {
        return false;
    }
    const uint32_t ms = (ctx.m + 63u) >> 6u;
    const uint32_t ns = (ctx.n + 63u) >> 6u;
    const uint32_t blks = ms * ns;
    if (!SgemmInRangeU32(blks, 1u, SgemmMinU32(ctx.maxCores, 8u)) || (ctx.m % ms) != 0u || (ctx.n % ns) != 0u) {
        return false;
    }
    const uint32_t mr = ctx.m / ms;
    const uint32_t nr = ctx.n / ns;
    const bool tileOk = (((mr | nr) & 15u) == 0u) && mr <= 64u && nr <= 64u &&
        static_cast<uint64_t>(mr) * ctx.k <= 16384ULL && static_cast<uint64_t>(ctx.k) * nr <= 16384ULL;
    const uint64_t wsCl = 2ULL * (
        SgemmAlign512(static_cast<uint64_t>(mr) * ctx.k * 2ULL) +
        SgemmAlign512(static_cast<uint64_t>(ctx.k) * nr * 2ULL));
    const uint64_t needWs = static_cast<uint64_t>(blks) * wsCl;
    if (!tileOk || needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_lean_1shot_kernel, blks, needWs,
        PackPrivP1(ms, ns, 1u, ctx.k, ctx.baseFlags), wsCl);
    return true;
}

static bool SgemmCanUseFastAtomicSk(const SgemmDispatchCtx& ctx, uint64_t totCE, uint32_t sk)
{
    const bool noRescale = (ctx.baseFlags & 16u) == 0u;
    const bool aligned = ((totCE & 63ULL) == 0ULL) && ((ctx.n & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ctx.c) & 31u) == 0u);
    return noRescale && aligned && (totCE <= 16384ULL) && (sk <= 12u);
}

static bool SgemmTryAtomicSkEhi(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = !ctx.transposeA && !ctx.transposeB && ctx.batch == 1u && ctx.maxCores >= 2u &&
        ctx.m <= 64u && ctx.n <= 64u && (ctx.n & 15u) == 0u && ctx.k >= 512u;
    if (!shapeOk) {
        return false;
    }
    const uint32_t sk = SgemmMinU32(SgemmMinU32((ctx.k + 255u) >> 8u, ctx.maxCores), ctx.kBlks);
    const uint32_t safeSk = (sk > 0u) ? sk : 1u;
    const uint32_t maxKp = (sk >= 2u) ? (((ctx.kBlks + safeSk - 1u) / safeSk) << 4u) : 999u;
    if (sk < 2u || maxKp > 256u || static_cast<uint64_t>(ctx.mPad) * maxKp > 16384ULL ||
        static_cast<uint64_t>(maxKp) * ctx.nPad > 16384ULL) {
        return false;
    }
    const uint64_t wsCl = 2ULL * (
        SgemmAlign512(static_cast<uint64_t>(ctx.mPad) * maxKp * 2ULL) +
        SgemmAlign512(static_cast<uint64_t>(maxKp) * ctx.nPad * 2ULL));
    const uint64_t totCE = static_cast<uint64_t>(ctx.m) * ctx.n;
    const bool fastAtomic = SgemmCanUseFastAtomicSk(ctx, totCE, sk);
    const uint64_t partStride = (totCE + 127ULL) & ~127ULL;
    const uint64_t needWs = static_cast<uint64_t>(sk) * wsCl +
        (fastAtomic ? 0ULL : (static_cast<uint64_t>(sk) * partStride * 4ULL));
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_atomic_sk_ehi_kernel, sk, needWs,
        PackPrivP1(1u, 1u, sk, maxKp, ctx.baseFlags | (fastAtomic ? 32768u : 0u)), wsCl);
    return true;
}

static bool SgemmTryNarrowPaths(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.transposeA || ctx.transposeB || !ctx.aligned32 || ctx.n >= 16u ||
        ctx.m < 64u || ctx.k < 256u || ctx.k > 1024u || (ctx.k & 7u) != 0u) {
        return false;
    }
    const uint32_t msMax = ctx.maxCores / ctx.batch;
    if (msMax < 1u) {
        return false;
    }
    const uint32_t ms = (ctx.mBlks < msMax) ? ctx.mBlks : msMax;
    const uint32_t maxMr = ((ctx.mBlks + ms - 1u) / ms) << 4;
    const uint32_t nSl = (ctx.k + 255u) >> 8;
    if (maxMr > 32u || nSl < 1u || nSl > 4u) {
        return false;
    }
    const uint32_t blks = ctx.batch * ms;
    const uint32_t kPadAll = nSl << 8;
    if ((((kPadAll >> 2) + ms - 1u) / ms) <= 64u) {
        const uint64_t aPl = SgemmAlign512(32ULL * 256ULL * 2ULL);
        const uint64_t bAllPl = SgemmAlign512(static_cast<uint64_t>(kPadAll) * 16ULL * 2ULL);
        const uint64_t clWs = static_cast<uint64_t>(nSl) * 2ULL * aPl;
        const uint64_t needWs = static_cast<uint64_t>(blks) * clWs + static_cast<uint64_t>(ctx.batch) * 2ULL * bAllPl;
        if (needWs <= WS_TOTAL_BYTES) {
            outRc = SgemmRunWsKernel(
                ctx, aclrtlaunch_sgemm_narrow_coop_mix11_kernel, blks, needWs,
                PackPrivP1(ms, 1u, 1u, 256u, ctx.baseFlags), clWs);
            return true;
        }
    }
    const uint64_t aPl = SgemmAlign512(static_cast<uint64_t>(maxMr) * 256ULL * 2ULL);
    const uint64_t bPl = SgemmAlign512(256ULL * 16ULL * 2ULL);
    const uint64_t wsCl = static_cast<uint64_t>(nSl) * 2ULL * (aPl + bPl);
    const uint64_t needWs = static_cast<uint64_t>(blks) * wsCl;
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_narrow_ehi_4slot_kernel, blks, needWs,
        PackPrivP1(ms, 1u, 1u, 256u, ctx.baseFlags), wsCl);
    return true;
}

static bool SgemmTrySplitK16Mix11(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = SgemmIsNNAligned(ctx) && ctx.batch == 1u && ctx.maxCores >= 16u &&
        SgemmInRangeU32(ctx.m, 128u, 256u) && SgemmInRangeU32(ctx.n, 128u, 256u) &&
        ((ctx.m | ctx.n) & 31u) == 0u && ctx.k >= 2048u && (ctx.k & 127u) == 0u;
    if (!shapeOk) {
        return false;
    }
    const uint32_t k128 = ctx.k >> 7;
    uint32_t skPick = 0u;
    for (uint32_t sk = SgemmMinU32(ctx.maxCores, 20u); sk >= 8u; --sk) {
        const uint32_t safeSk = (sk > 0u) ? sk : 1u;
        if ((k128 % safeSk) == 0u && (k128 / safeSk) <= 2u) {
            skPick = sk;
            break;
        }
    }
    if (skPick < 8u) {
        return false;
    }
    const uint32_t mr = ctx.m >> 1;
    const uint64_t halfCE = static_cast<uint64_t>(mr) * ctx.n;
    const uint32_t maxV = (static_cast<uint32_t>(halfCE >> 6) + (2u * skPick) - 1u) / (2u * skPick);
    if (static_cast<uint64_t>(maxV) * 64ULL * skPick * 4ULL > 163840ULL) {
        return false;
    }
    const uint64_t aP = SgemmAlign512(static_cast<uint64_t>(mr) * 128ULL * 2ULL);
    const uint64_t bP = SgemmAlign512(128ULL * static_cast<uint64_t>(ctx.n) * 2ULL);
    const uint64_t clStr = static_cast<uint64_t>(k128 / skPick) * (4ULL * aP + 2ULL * bP);
    const uint64_t partStride = (static_cast<uint64_t>(ctx.m) * ctx.n + 127ULL) & ~127ULL;
    const uint64_t needWs = static_cast<uint64_t>(skPick) * (clStr + partStride * 4ULL);
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_splitk_16_mix11_kernel, skPick, needWs,
        PackPrivP1(2u, 1u, skPick, 128u, ctx.baseFlags), clStr);
    return true;
}

static bool SgemmCheckPrivOneShotFit(
    const SgemmDispatchCtx& ctx, uint32_t aElems, uint32_t bElems, bool& useSB)
{
    if (aElems > 32768u || bElems > 32768u) {
        return false;
    }
    const bool stdFit = (aElems <= 24576u && bElems <= 24576u);
    const uint32_t bQ = bElems >> 2;
    const bool sbCand = (!ctx.transposeB && (ctx.kPad & 63u) == 0u &&
        (aElems + bQ <= 24576u) && (bElems - bQ <= 24576u));
    if (!stdFit && !sbCand) {
        return false;
    }
    useSB = (!stdFit) || (sbCand && (bElems > aElems) && (aElems + bQ < bElems));
    return true;
}

static void SgemmEvalPrivOneShotNs(
    const SgemmDispatchCtx& ctx, uint32_t ms, uint32_t maxTm, uint32_t nsMax, SgemmPrivBest& best)
{
    for (uint32_t ns = 1u; ns <= nsMax; ++ns) {
        const uint32_t maxNBlks = (ctx.nBlks + ns - 1u) / ns;
        if (maxNBlks > 8u) {
            continue;
        }
        const uint32_t maxTn = maxNBlks << 4;
        const uint32_t aElems = maxTm * ctx.kPad;
        const uint32_t bElems = ctx.kPad * maxTn;
        bool useSB = false;
        if (!SgemmCheckPrivOneShotFit(ctx, aElems, bElems, useSB)) {
            continue;
        }
        const uint64_t wsCl = 2ULL * (
            SgemmAlign512(static_cast<uint64_t>(aElems) * 2ULL) +
            SgemmAlign512(static_cast<uint64_t>(bElems) * 2ULL));
        const uint32_t blks = ctx.batch * ms * ns;
        if (wsCl * blks > PRIV_WS_CAP_BYTES) {
            continue;
        }
        const uint32_t bQ = bElems >> 2;
        const uint64_t aivMax = useSB ? SgemmMaxU64(aElems + bQ, bElems - bQ) : SgemmMaxU64(aElems, bElems);
        const uint64_t cubeMax = (static_cast<uint64_t>(maxTm) * maxTn * ctx.kPad) >> 7;
        const uint64_t score = aivMax * 2ULL + cubeMax + static_cast<uint64_t>(blks) * 5500ULL;
        if (score < best.score) {
            best.score = score;
            best.ms = ms;
            best.ns = ns;
            best.sk = 1u;
            best.tk = ctx.kPad;
            best.wsCl = static_cast<uint32_t>(wsCl);
            best.blks = blks;
            best.extraFlags = 8192u | (useSB ? 2048u : 0u);
        }
    }
}

static void SgemmEvalPrivSplitKLoop(
    const SgemmDispatchCtx& ctx, uint32_t ms, uint32_t ns,
    uint32_t maxTm, uint32_t maxTn, uint32_t skLim, SgemmPrivBest& best)
{
    const uint64_t partStride = (static_cast<uint64_t>(ctx.batch) * ctx.m * ctx.n + 127ULL) & ~127ULL;
    for (uint32_t sk = 2u; sk <= skLim; ++sk) {
        const uint32_t maxKp = (ctx.k >= 128u * sk)
            ? ((((ctx.k + 127u) >> 7) + sk - 1u) / sk) << 7
            : (((ctx.kBlks + sk - 1u) / sk) << 4);
        const uint32_t aElems = maxTm * maxKp;
        const uint32_t bElems = maxKp * maxTn;
        if (maxKp > 256u || aElems > 24576u || bElems > 24576u) {
            continue;
        }
        const uint64_t wsCl = 2ULL * (
            SgemmAlign512(static_cast<uint64_t>(aElems) * 2ULL) +
            SgemmAlign512(static_cast<uint64_t>(bElems) * 2ULL));
        const uint32_t blks = ctx.batch * ms * ns * sk;
        if (wsCl * blks + static_cast<uint64_t>(sk) * partStride * 4ULL > PRIV_WS_CAP_BYTES) {
            continue;
        }
        const uint64_t aivMax = (aElems > bElems) ? aElems : bElems;
        const uint64_t cubeMax = (static_cast<uint64_t>(maxTm) * maxTn * maxKp) >> 7;
        const uint64_t alignPen = (ctx.k < 128u * sk) ? 4000ULL : 0ULL;
        const uint64_t score = aivMax * 2ULL + cubeMax + alignPen + static_cast<uint64_t>(blks) * 5500ULL;
        if (score < best.score) {
            best.score = score;
            best.ms = ms;
            best.ns = ns;
            best.sk = sk;
            best.tk = 128u;
            best.wsCl = static_cast<uint32_t>(wsCl);
            best.blks = blks;
            best.extraFlags = 8192u;
        }
    }
}

static void SgemmSearchPrivSplitK(const SgemmDispatchCtx& ctx, uint32_t cpb, SgemmPrivBest& best)
{
    if (ctx.m > 128u || ctx.n > 128u || ctx.k < 384u || cpb < 2u) {
        return;
    }
    for (uint32_t ms = 1u; ms <= cpb && ms <= ctx.mBlks; ++ms) {
        const uint32_t maxTm = ((ctx.mBlks + ms - 1u) / ms) << 4;
        if (maxTm > 128u) {
            continue;
        }
        for (uint32_t ns = 1u; ms * ns * 2u <= cpb && ns <= ctx.nBlks; ++ns) {
            const uint32_t maxTn = ((ctx.nBlks + ns - 1u) / ns) << 4;
            if (maxTn > 128u) {
                continue;
            }
            uint32_t skLim = cpb / (ms * ns);
            if (skLim > ctx.kBlks) {
                skLim = ctx.kBlks;
            }
            SgemmEvalPrivSplitKLoop(ctx, ms, ns, maxTm, maxTn, skLim, best);
        }
    }
}

static uint32_t SgemmPickPrivDbTk(uint32_t maxTm, uint32_t maxTn)
{
    const uint32_t tkRaw = 8192u / SgemmMaxU32(maxTm, maxTn);
    if (tkRaw >= 256u) {
        return 256u;
    }
    if (tkRaw >= 128u) {
        return 128u;
    }
    return (tkRaw >= 64u) ? 64u : 0u;
}

static void SgemmEvalPrivDbNs(
    const SgemmDispatchCtx& ctx, uint32_t ms, uint32_t maxTm, uint32_t nsMax, SgemmPrivBest& best)
{
    const uint64_t aivWt = (ctx.k > 256u) ? 1ULL : 2ULL;
    const uint64_t blkWt = (ctx.k > 256u) ? 3500ULL : 5500ULL;
    const uint64_t stepWt = (ctx.k > 256u) ? 14000ULL : 2200ULL;
    for (uint32_t ns = 1u; ns <= nsMax; ++ns) {
        const uint32_t maxTn = ((ctx.nBlks + ns - 1u) / ns) << 4;
        if ((ctx.k > 256u && ms > 1u && ns > 1u) || maxTn > 128u) {
            continue;
        }
        const uint32_t tk = SgemmPickPrivDbTk(maxTm, maxTn);
        if (tk == 0u) {
            continue;
        }
        const uint64_t wsCl = 4ULL * (
            SgemmAlign512(static_cast<uint64_t>(maxTm) * tk * 2ULL) +
            SgemmAlign512(static_cast<uint64_t>(tk) * maxTn * 2ULL));
        const uint32_t blks = ctx.batch * ms * ns;
        if (wsCl * blks > PRIV_WS_CAP_BYTES) {
            continue;
        }
        const uint32_t numK = (ctx.k + tk - 1u) / tk;
        const uint64_t aivPerCl = static_cast<uint64_t>(SgemmMaxU32(maxTm, maxTn)) * ctx.k;
        const uint64_t cubePerCl = (static_cast<uint64_t>(maxTm) * maxTn * ctx.k) >> 7;
        const uint64_t score = aivPerCl * aivWt + cubePerCl +
            static_cast<uint64_t>(numK) * stepWt + static_cast<uint64_t>(blks) * blkWt;
        if (score < best.score) {
            best.score = score;
            best.ms = ms;
            best.ns = ns;
            best.sk = 1u;
            best.tk = tk;
            best.wsCl = static_cast<uint32_t>(wsCl);
            best.blks = blks;
            best.extraFlags = (!ctx.transposeB && ns == 1u && ctx.n < 16u && tk <= 256u) ? 16384u : 0u;
        }
    }
}

static void SgemmSearchPrivOneShot(const SgemmDispatchCtx& ctx, uint32_t cpb, SgemmPrivBest& best)
{
    if (ctx.k > 256u) {
        return;
    }
    const uint32_t msLim = SgemmMinU32(cpb, ctx.mBlks);
    for (uint32_t ms = 1u; ms <= msLim; ++ms) {
        const uint32_t maxMBlks = (ctx.mBlks + ms - 1u) / ms;
        if (maxMBlks <= 8u) {
            SgemmEvalPrivOneShotNs(ctx, ms, maxMBlks << 4, SgemmMinU32(cpb / ms, ctx.nBlks), best);
        }
    }
}

static void SgemmSearchPrivDb(const SgemmDispatchCtx& ctx, uint32_t cpb, SgemmPrivBest& best)
{
    if (ctx.k > 256u && ctx.m > 64u && ctx.n > 64u) {
        return;
    }
    const uint32_t msLim = SgemmMinU32(cpb, ctx.mBlks);
    for (uint32_t ms = 1u; ms <= msLim; ++ms) {
        const uint32_t maxTm = ((ctx.mBlks + ms - 1u) / ms) << 4;
        if (maxTm <= 128u) {
            SgemmEvalPrivDbNs(ctx, ms, maxTm, SgemmMinU32(cpb / ms, ctx.nBlks), best);
        }
    }
}

static bool SgemmTryPrivFast(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.batch > ctx.maxCores || ctx.m > 256u || ctx.n > 256u || ctx.k > 2048u) {
        return false;
    }
    const uint32_t cpb = ctx.maxCores / ctx.batch;
    SgemmPrivBest best;
    best.tk = ctx.kPad;
    SgemmSearchPrivOneShot(ctx, cpb, best);
    SgemmSearchPrivSplitK(ctx, cpb, best);
    SgemmSearchPrivDb(ctx, cpb, best);
    if (best.score == ~0ULL) {
        return false;
    }
    const uint64_t partStride = (static_cast<uint64_t>(ctx.batch) * ctx.m * ctx.n + 127ULL) & ~127ULL;
    const uint64_t partBytes = (best.sk > 1u) ? (static_cast<uint64_t>(best.sk) * partStride * 4ULL) : 0ULL;
    const uint64_t needWs = static_cast<uint64_t>(best.blks) * best.wsCl + partBytes;
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_priv_fast_kernel, best.blks, needWs,
        PackPrivP1(best.ms, best.ns, best.sk, best.tk, ctx.baseFlags | best.extraFlags), best.wsCl);
    return true;
}

static bool SgemmTryCoop1024S3Mix11(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = SgemmIsNNAligned(ctx) && ctx.batch == 1u && ctx.maxCores >= 16u &&
        SgemmInRangeU32(ctx.m, 512u, 1024u) && SgemmInRangeU32(ctx.n, 513u, 1024u) &&
        SgemmInRangeU32(ctx.k, 512u, 1024u) &&
        ((ctx.k & 127u) | (ctx.m & 15u) | (ctx.n & 127u)) == 0u && (ctx.n >> 3) >= 64u;
    if (!shapeOk) {
        return false;
    }
    const uint32_t ms = ctx.maxCores >> 2;
    const uint32_t maxMr = ((ctx.mBlks + ms - 1u) / ms) << 4;
    const uint32_t minMr = (ctx.mBlks / ms) << 4;
    if (maxMr > 224u || minMr < 96u) {
        return false;
    }
    const uint64_t aP = SgemmAlign512(static_cast<uint64_t>(ctx.m) * 128ULL * 2ULL);
    const uint64_t bP = SgemmAlign512(static_cast<uint64_t>(ctx.k) * (ctx.n >> 3) * 2ULL);
    const uint64_t needWs = static_cast<uint64_t>(ctx.k >> 7) * 2ULL * aP + 16ULL * bP;
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_coop_1024_s3_mix11_kernel, ms * 4u, needWs,
        PackCoopP1(1u, ms, 4u, 1u, ctx.n >> 1, 128u, 3u), ctx.baseFlags);
    return true;
}

static bool SgemmTryCoop512Mix11(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    const bool shapeOk = SgemmIsNNAligned(ctx) && ctx.maxCores >= 16u &&
        SgemmInRangeU32(ctx.batch, 2u, 4u) && SgemmInRangeU32(ctx.m, 384u, 512u) &&
        ctx.n == 512u && SgemmInRangeU32(ctx.k, 256u, 512u) &&
        ((ctx.m & 15u) | (ctx.k & 127u)) == 0u;
    if (!shapeOk) {
        return false;
    }
    const uint32_t nNTAll = ctx.n >> 8;
    const uint32_t ns = (ctx.batch == 2u) ? 2u : 1u;
    const uint32_t ms = SgemmMinU32(ctx.maxCores / (ctx.batch * ns), ctx.mBlks);
    const uint32_t maxMr = (ms > 0u) ? (((ctx.mBlks + ms - 1u) / ms) << 4) : 999u;
    const uint32_t blks = ctx.batch * ms * ns;
    const uint32_t nNT = nNTAll / ns;
    if (!SgemmInRangeU32(blks, 1u, ctx.maxCores) || ms < 4u || maxMr > 112u || !SgemmInRangeU32(nNT, 1u, 2u)) {
        return false;
    }
    const uint64_t aP = SgemmAlign512(static_cast<uint64_t>(ctx.m) * 128ULL * 2ULL);
    const uint64_t bP = SgemmAlign512(static_cast<uint64_t>(ctx.k) * 256ULL * 2ULL);
    const uint64_t bStr = static_cast<uint64_t>(ctx.k >> 7) * 2ULL * aP + static_cast<uint64_t>(nNTAll) * 2ULL * bP;
    const uint64_t needWs = static_cast<uint64_t>(ctx.batch) * bStr;
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_coop_512_mix11_kernel, blks, needWs,
        PackCoopP1(ctx.batch, ms, ns, 1u, ctx.n, 128u, 2u), ctx.baseFlags);
    return true;
}

static void SgemmEvalCoopCandidate(
    const SgemmDispatchCtx& ctx, const SgemmCoopWaveInfo& w,
    uint32_t ms, uint32_t ns, uint32_t maxTm, uint32_t maxTn, uint32_t sk, SgemmCoopBest& best)
{
    const uint32_t blks = w.bw * ms * ns * sk;
    if (!SgemmInRangeU32(blks, 1u, ctx.maxCores)) {
        return;
    }
    const uint32_t maxTkPart = (sk > 1u && ctx.k >= 128u * sk)
        ? ((((ctx.k + 127u) >> 7) + sk - 1u) / sk) << 7
        : (((ctx.kBlks + sk - 1u) / sk) << 4);
    const uint32_t tn0 = SgemmMinU32(maxTn, 128u);
    const uint64_t cubeMac = (static_cast<uint64_t>(maxTm) * maxTn * maxTkPart * 3ULL) >> 12;
    const uint64_t barPen = (maxTm * tn0 < 4096u) ? (static_cast<uint64_t>((maxTkPart + 63u) >> 6) * 300ULL) : 0ULL;
    uint64_t aLoad = static_cast<uint64_t>(maxTm) * maxTkPart;
    uint64_t bLoad = static_cast<uint64_t>(maxTn) * maxTkPart;
    if (!ctx.transposeB && maxTn < SgemmMinU32(ctx.n, 128u)) {
        const uint32_t safeMaxTn = (maxTn > 0u) ? maxTn : 1u;
        bLoad = (bLoad * 128ULL) / safeMaxTn;
    }
    if (ctx.transposeA && maxTm < SgemmMinU32(ctx.m, 128u)) {
        const uint32_t safeMaxTm = (maxTm > 0u) ? maxTm : 1u;
        aLoad = (aLoad * 128ULL) / safeMaxTm;
    }
    const uint64_t waveCube = cubeMac + barPen + (((aLoad + bLoad) * 4ULL) >> 8) + 150ULL;
    const uint64_t aivElems = static_cast<uint64_t>(w.bw) * ctx.k * (ctx.m + (w.nwBlks << 4));
    const uint64_t waveAiv = (aivElems * 4ULL / (2ULL * blks)) / 12ULL + 120ULL;
    const uint64_t hiW = SgemmMaxU64(waveCube, waveAiv);
    const uint64_t loW = waveCube + waveAiv - hiW;
    uint64_t score = static_cast<uint64_t>(w.numWaves) * (hiW + (loW >> 2));
    if (sk > 1u) {
        score += static_cast<uint64_t>(sk) * 45ULL;
    }
    if (blks == 16u && ctx.maxCores >= 20u) {
        score += 400ULL;
    }
    if (score < best.score) {
        best.score = score;
        best.bw = w.bw;
        best.nwSize = w.nwSize;
        best.ms = ms;
        best.ns = ns;
        best.sk = sk;
        best.blks = blks;
    }
}

static void SgemmSearchCoopStrips(
    const SgemmDispatchCtx& ctx, const SgemmCoopWaveInfo& w, uint32_t minMS, SgemmCoopBest& best)
{
    uint32_t maxMS = w.budget / w.minNS;
    if (maxMS > ctx.mBlks) {
        maxMS = ctx.mBlks;
    }
    uint32_t skCapByK = ctx.k / 128u;
    if (skCapByK < 1u) {
        skCapByK = 1u;
    }
    for (uint32_t ms = minMS; ms <= maxMS; ++ms) {
        const uint32_t maxMBlks = (ctx.mBlks + ms - 1u) / ms;
        if (maxMBlks > 8u) {
            continue;
        }
        uint32_t maxNS = w.budget / ms;
        if (maxNS > w.nwBlks) {
            maxNS = w.nwBlks;
        }
        for (uint32_t ns = w.minNS; ns <= maxNS; ++ns) {
            const uint32_t maxNBlks = (w.nwBlks + ns - 1u) / ns;
            const uint32_t maxTn = maxNBlks << 4;
            if (maxNBlks > 16u || (ns > 1u && maxTn > 128u && maxTn < 256u)) {
                continue;
            }
            uint32_t skMax = w.allowSK ? (w.budget / (ms * ns)) : 1u;
            if (skMax > ctx.kBlks) {
                skMax = ctx.kBlks;
            }
            if (skMax > skCapByK) {
                skMax = skCapByK;
            }
            if (skMax > 20u) {
                skMax = 20u;
            }
            SgemmEvalCoopCandidate(ctx, w, ms, ns, maxMBlks << 4, maxTn, 1u, best);
            if (skMax > 1u) {
                SgemmEvalCoopCandidate(ctx, w, ms, ns, maxMBlks << 4, maxTn, skMax, best);
            }
        }
    }
}

static void SgemmSearchCoopForNumNW(
    const SgemmDispatchCtx& ctx, uint32_t numNW, uint32_t minMS, SgemmCoopBest& best)
{
    const uint32_t safeNumNW = (numNW > 0u) ? numNW : 1u;
    const uint32_t nwBlks = (safeNumNW == 1u) ? ctx.nBlks : ((ctx.nBlks + safeNumNW - 1u) / safeNumNW);
    uint32_t nwSize = (safeNumNW == 1u) ? ctx.n : (nwBlks << 4);
    if (nwSize > ctx.n) {
        nwSize = ctx.n;
    }
    const uint32_t safeNwSize = (nwSize > 0u) ? nwSize : 1u;
    const uint32_t realNumNW = (ctx.n + safeNwSize - 1u) / safeNwSize;
    uint32_t minNS = (nwBlks + 15u) >> 4;
    if (minNS < 1u) {
        minNS = 1u;
    }
    if (minMS * minNS > ctx.maxCores) {
        return;
    }
    uint32_t maxBW = ctx.maxCores / (minMS * minNS);
    if (maxBW > ctx.batch) {
        maxBW = ctx.batch;
    }
    uint32_t bwCands[6];
    uint32_t nBw = 0u;
    bwCands[nBw++] = 1u;
    for (uint32_t v = 2u; v <= 4u && v <= maxBW; ++v) {
        bwCands[nBw++] = v;
    }
    if (maxBW > 4u) {
        bwCands[nBw++] = maxBW;
    }
    if (ctx.batch <= maxBW && ctx.batch > 4u && ctx.batch != maxBW) {
        bwCands[nBw++] = ctx.batch;
    }
    for (uint32_t bi = 0u; bi < nBw; ++bi) {
        const uint32_t bw = bwCands[bi];
        const uint32_t numWaves = ((ctx.batch + bw - 1u) / bw) * realNumNW;
        const SgemmCoopWaveInfo w{
            nwBlks, nwSize, minNS, bw, numWaves, ctx.maxCores / bw,
            (numWaves == 1u && ctx.k >= 256u && ctx.kBlks >= 4u)
        };
        SgemmSearchCoopStrips(ctx, w, minMS, best);
    }
}

static uint32_t SgemmComputeCoopKSlice(
    const SgemmDispatchCtx& ctx, const SgemmCoopBest& best, uint32_t nwPadMax, uint32_t numWaves, uint64_t ws1Shot)
{
    const bool useOneShot = (ws1Shot <= PRIV_WS_CAP_BYTES) &&
        ((numWaves == 1u) || (2ULL * ws1Shot <= WS_TOTAL_BYTES));
    if (useOneShot) {
        return ctx.k;
    }
    const uint64_t bytesPerK = 4ULL * static_cast<uint64_t>(best.bw) * (static_cast<uint64_t>(ctx.mPad) + nwPadMax);
    const uint64_t maxKsByWs = (bytesPerK > 0ULL) ? (4194304ULL / bytesPerK) : 128ULL;
    uint32_t kSlice = 64u;
    if (maxKsByWs >= 128ULL) {
        kSlice = static_cast<uint32_t>((maxKsByWs / 128ULL) * 128ULL);
    } else if (maxKsByWs < 64ULL) {
        kSlice = static_cast<uint32_t>((maxKsByWs / 16ULL) * 16ULL);
        if (kSlice < 16u) {
            kSlice = 16u;
        }
    }
    if (best.sk == 1u && ctx.k >= 512u && kSlice > 1024u) {
        kSlice = 1024u;
    }
    if (best.sk > 1u) {
        const uint32_t minKs = ((128u * best.sk) + 127u) & ~127u;
        if (kSlice < minKs) {
            kSlice = minKs;
        }
    }
    return (kSlice > ctx.k) ? ctx.k : kSlice;
}

static bool SgemmLaunchCoopBest(const SgemmDispatchCtx& ctx, const SgemmCoopBest& best, int32_t& outRc)
{
    const uint32_t numBW = (ctx.batch + best.bw - 1u) / best.bw;
    const uint32_t numNW = (ctx.n + best.nwSize - 1u) / best.nwSize;
    const uint32_t numWaves = numBW * numNW;
    const uint32_t nwPadMax = (best.nwSize + 15u) & ~15u;
    const uint64_t aPlane1 = SgemmPlaneAlign(static_cast<uint64_t>(best.bw) * ctx.mPad * ctx.kPad);
    const uint64_t bPlane1 = SgemmPlaneAlign(static_cast<uint64_t>(best.bw) * ctx.kPad * nwPadMax);
    const uint32_t kSliceRaw = SgemmComputeCoopKSlice(ctx, best, nwPadMax, numWaves, 2ULL * (aPlane1 + bPlane1));
    const uint32_t kSlice = (kSliceRaw > 0u) ? kSliceRaw : 1u;
    const uint32_t numSlices = (ctx.k + kSlice - 1u) / kSlice;
    uint32_t cFlags = ctx.baseFlags;
    if (best.sk == 1u && (ctx.baseFlags & 16u) != 0u && best.nwSize > 128u * best.ns) {
        cFlags |= 65536u;
    }
    bool useSharedFullN = false;
    if (numSlices == 1u && numNW > 1u && best.sk == 1u) {
        const uint64_t slotFullN = 2ULL * (aPlane1 + SgemmPlaneAlign(static_cast<uint64_t>(best.bw) * ctx.kPad * ctx.nPad));
        const uint64_t needFullN = (numBW == 1u) ? slotFullN : (2ULL * slotFullN);
        if (slotFullN <= PRIV_WS_CAP_BYTES && needFullN <= WS_TOTAL_BYTES) {
            useSharedFullN = true;
            cFlags |= 32768u;
        }
    }
    const uint32_t ksPadMax = (SgemmMinU32(ctx.k, kSlice) + 15u) & ~15u;
    const uint64_t slotBytes = 2ULL * (
        SgemmPlaneAlign(static_cast<uint64_t>(best.bw) * ctx.mPad * ksPadMax) +
        SgemmPlaneAlign(static_cast<uint64_t>(best.bw) * ksPadMax * (useSharedFullN ? ctx.nPad : nwPadMax)));
    const bool singleSlot = useSharedFullN ? (numBW == 1u) : (numWaves == 1u && numSlices == 1u);
    const uint64_t partStride = (static_cast<uint64_t>(ctx.batch) * ctx.m * ctx.n + 127ULL) & ~127ULL;
    const uint64_t needWs = (singleSlot ? slotBytes : 2ULL * slotBytes) +
        ((best.sk > 1u) ? (static_cast<uint64_t>(best.sk) * partStride * 4ULL) : 0ULL);
    if (needWs > WS_TOTAL_BYTES) {
        return false;
    }
    outRc = SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_coop_kslice_kernel, best.blks, needWs,
        PackCoopP1(best.bw, best.ms, best.ns, best.sk, best.nwSize, kSlice, 128u), cFlags);
    return true;
}

static bool SgemmTryCoopKSlice(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    if (ctx.m > 1024u) {
        return false;
    }
    const uint32_t minMS = SgemmMaxU32((ctx.mBlks + 7u) >> 3, 1u);
    if (minMS > ctx.maxCores) {
        return false;
    }
    SgemmCoopBest best;
    best.nwSize = ctx.n;
    best.ms = minMS;
    best.blks = minMS;
    const uint32_t maxNW = SgemmClampU32((ctx.nBlks + 15u) >> 4, 1u, 8u);
    for (uint32_t numNW = 1u; numNW <= maxNW; ++numNW) {
        SgemmSearchCoopForNumNW(ctx, numNW, minMS, best);
    }
    if (best.score == ~0ULL) {
        return false;
    }
    return SgemmLaunchCoopBest(ctx, best, outRc);
}

static SgemmMixPlan SgemmBuildMixPlan(const SgemmDispatchCtx& ctx)
{
    SgemmMixPlan p{};
    p.candPadB16 = (!ctx.transposeB && ctx.n < 16u);
    p.candPadAK = (ctx.transposeA && (ctx.k & 15u) != 0u);
    p.candPadBK = (!ctx.transposeB && !p.candPadB16 && (ctx.k & 15u) != 0u);
    p.cleanContig = (!p.candPadB16 && !p.candPadAK && !p.candPadBK);
    p.aOneElems = p.candPadAK ? (static_cast<uint64_t>(ctx.kPad) * ctx.mPad) : (static_cast<uint64_t>(ctx.m) * ctx.k);
    p.bOneElems = p.candPadB16 ? (static_cast<uint64_t>(ctx.kPad) * 16ULL)
        : (p.candPadBK ? (static_cast<uint64_t>(ctx.kPad) * ctx.nPad) : (static_cast<uint64_t>(ctx.k) * ctx.n));
    p.oneBatchBytes = 2ULL * (SgemmPlaneAlign(p.aOneElems) + SgemmPlaneAlign(p.bOneElems));
    p.useKStripe = (p.oneBatchBytes > WS_TOTAL_BYTES);
    p.batchChunk = 1u;
    p.kStripe = ctx.k;
    if (!p.useKStripe) {
        p.batchChunk = SgemmClampU32(static_cast<uint32_t>(WS_TOTAL_BYTES / p.oneBatchBytes), 1u, ctx.batch);
    } else {
        p.candPadB16 = false;
        p.candPadAK = false;
        p.candPadBK = false;
        p.cleanContig = false;
        const uint64_t denom = 4ULL * (static_cast<uint64_t>(ctx.mPad) + static_cast<uint64_t>(ctx.nPad));
        const uint32_t ksRaw = static_cast<uint32_t>((((WS_TOTAL_BYTES - 8192ULL) / denom) / 128ULL) * 128ULL);
        p.kStripe = SgemmClampU32(ksRaw, 64u, ctx.k);
    }
    p.effB = p.useKStripe ? 1u : p.batchChunk;
    const uint32_t padBits = (static_cast<uint32_t>(p.useKStripe) << 5) |
        (static_cast<uint32_t>(p.candPadB16) << 6) |
        (static_cast<uint32_t>(p.candPadAK) << 7) |
        (static_cast<uint32_t>(p.candPadBK) << 8);
    p.flags = ctx.baseFlags | padBits;
    return p;
}

static bool SgemmCheckSuperEligible(
    const SgemmDispatchCtx& ctx, const SgemmMixPlan& p, uint32_t superTiles, uint32_t& superSplitK)
{
    superSplitK = 1u;
    if (ctx.m < 128u || ctx.n < 256u || ctx.k < 128u) {
        return false;
    }
    if (p.useKStripe) {
        return superTiles >= 12u;
    }
    if (p.cleanContig && superTiles <= 4u && ctx.k >= 1024u) {
        const uint64_t outBytes = SgemmAlign512(static_cast<uint64_t>(p.effB) * ctx.m * ctx.n * 4ULL);
        const uint64_t freeWs = (WS_TOTAL_BYTES > p.effB * p.oneBatchBytes)
            ? (WS_TOTAL_BYTES - p.effB * p.oneBatchBytes) : 0ULL;
        const uint32_t safeSuperTiles = (superTiles > 0u) ? superTiles : 1u;
        uint32_t sk = ctx.maxCores / safeSuperTiles;
        const uint32_t maxByK = ctx.k / 256u;
        const uint32_t maxByWs = (outBytes > 0ULL) ? static_cast<uint32_t>(freeWs / outBytes) : 1u;
        if (maxByK < sk) {
            sk = maxByK;
        }
        if (maxByWs < sk) {
            sk = maxByWs;
        }
        if (sk >= 4u) {
            superSplitK = sk;
            return true;
        }
    }
    const uint32_t w64 = superTiles * ((ctx.k + 63u) / 64u);
    return (superTiles >= 12u) || (w64 >= 2u * ctx.maxCores && ctx.k >= 512u);
}

static uint32_t SgemmFinalizeSuperBlocks(
    const SgemmDispatchCtx& ctx, const SgemmMixPlan& p,
    uint32_t superTiles, uint32_t superSplitK, uint32_t numKL1, bool& useStreamK)
{
    const uint32_t totalW = superTiles * numKL1;
    const bool skCand = (superSplitK == 1u && !p.useKStripe && ctx.maxCores > 1u &&
        numKL1 >= 2u && (superTiles % ctx.maxCores) != 0u && totalW >= ctx.maxCores);
    useStreamK = skCand && (((totalW + ctx.maxCores - 1u) / ctx.maxCores) <
        ((superTiles + ctx.maxCores - 1u) / ctx.maxCores) * numKL1);
    uint32_t blocks = (superSplitK > 1u) ? (superTiles * superSplitK)
        : SgemmMinU32(useStreamK ? totalW : superTiles, ctx.maxCores);
    const uint64_t splitBytes = static_cast<uint64_t>(p.effB) *
        (static_cast<uint64_t>(ctx.m) * ctx.k + static_cast<uint64_t>(ctx.k) * ctx.n) * 4ULL;
    if (splitBytes >= 262144ULL) {
        blocks = SgemmMaxU32(blocks, ctx.maxCores);
    }
    blocks = SgemmClampU32(blocks, 1u, ctx.maxCores);
    const uint32_t safeBlocks = (blocks > 0u) ? blocks : 1u;
    if (superSplitK > 1u || blocks <= 1u || (superTiles % safeBlocks) == 0u || totalW < blocks) {
        useStreamK = false;
    }
    return blocks;
}

static bool SgemmTrySuperMix(const SgemmDispatchCtx& ctx, const SgemmMixPlan& p, int32_t& outRc)
{
    const uint32_t superMT = (ctx.m + 127u) / 128u;
    const uint32_t superNT = (ctx.n + 255u) / 256u;
    const uint32_t superTiles = p.effB * superMT * superNT;
    uint32_t superSplitK = 1u;
    if (!SgemmCheckSuperEligible(ctx, p, superTiles, superSplitK)) {
        return false;
    }
    const bool smallK = !p.useKStripe && superSplitK == 1u &&
        superTiles * ((ctx.k + 127u) / 128u) < 6u * ctx.maxCores && ctx.k <= 512u;
    const uint32_t tkL1 = smallK ? 64u : 128u;
    bool useStreamK = false;
    const uint32_t blocks = SgemmFinalizeSuperBlocks(
        ctx, p, superTiles, superSplitK, (ctx.k + tkL1 - 1u) / tkL1, useStreamK);
    const bool overlapEpi = (superSplitK == 1u && !useStreamK && !p.useKStripe && ctx.scaleSum != 0);
    const uint32_t flags = p.flags | (static_cast<uint32_t>(overlapEpi) << 9) |
        (static_cast<uint32_t>(useStreamK) << 10);
    const uint64_t needWs = CalcMixWsBytes(ctx, p, blocks, 128u, 256u, useStreamK, superSplitK);
    const SgemmWsLaunchFn fn = (p.cleanContig && !p.useKStripe)
        ? aclrtlaunch_sgemm_super_clean_kernel : aclrtlaunch_sgemm_super_general_kernel;
    outRc = SgemmRunWsKernel(
        ctx, fn, blocks, needWs,
        PackMixP1(128u, 256u, tkL1, superMT, superNT, p.batchChunk, superSplitK), PackMixP2(p.kStripe, flags));
    return true;
}

static void SgemmSelectGeneralTiles(const SgemmDispatchCtx& ctx, const SgemmMixPlan& p, uint32_t& tm, uint32_t& tn)
{
    tm = NextPow2Tile(ctx.m);
    tn = NextPow2Tile(ctx.n);
    for (int iter = 0; iter < 6; ++iter) {
        uint64_t bestCost = EvalTileLoad(ctx.m, ctx.n, p.effB, ctx.maxCores, tm, tn);
        uint32_t bestTm = tm;
        uint32_t bestTn = tn;
        if (tm > 16u) {
            const uint64_t c1 = EvalTileLoad(ctx.m, ctx.n, p.effB, ctx.maxCores, tm >> 1, tn);
            if (c1 < bestCost) {
                bestCost = c1;
                bestTm = tm >> 1;
            }
        }
        if (tn > 16u) {
            const uint64_t c2 = EvalTileLoad(ctx.m, ctx.n, p.effB, ctx.maxCores, tm, tn >> 1);
            if (c2 < bestCost) {
                bestTm = tm;
                bestTn = tn >> 1;
            }
        }
        if (bestTm == tm && bestTn == tn) {
            break;
        }
        tm = bestTm;
        tn = bestTn;
    }
}

static uint32_t SgemmFinalizeGeneralBlocks(
    const SgemmDispatchCtx& ctx, const SgemmMixPlan& p, uint32_t totalT, uint32_t numKL1, bool& useStreamK)
{
    const uint32_t totalW = totalT * numKL1;
    const uint32_t rem = totalT % ctx.maxCores;
    const bool skShape = !p.useKStripe && ctx.maxCores > 1u && numKL1 >= 2u && rem != 0u && totalW >= ctx.maxCores &&
        (totalT <= ctx.maxCores / 2u || (totalT > ctx.maxCores && rem * 4u <= ctx.maxCores * 3u));
    useStreamK = skShape && (((totalW + ctx.maxCores - 1u) / ctx.maxCores) * 10u <
        ((totalT + ctx.maxCores - 1u) / ctx.maxCores) * numKL1 * 8u);
    uint32_t blocks = useStreamK ? ctx.maxCores : totalT;
    const uint64_t splitBytes = static_cast<uint64_t>(p.effB) *
        (static_cast<uint64_t>(ctx.m) * ctx.k + static_cast<uint64_t>(ctx.k) * ctx.n) * 4ULL;
    if (splitBytes >= 65536ULL && blocks < ctx.maxCores) {
        blocks = SgemmMaxU32(blocks, static_cast<uint32_t>((splitBytes + 32767ULL) / 32768ULL));
    }
    blocks = SgemmClampU32(blocks, 1u, ctx.maxCores);
    const uint32_t safeBlocks = (blocks > 0u) ? blocks : 1u;
    if (blocks <= 1u || (totalT % safeBlocks) == 0u || totalW < blocks) {
        useStreamK = false;
    }
    return blocks;
}

static int32_t SgemmLaunchGeneralMix(const SgemmDispatchCtx& ctx, const SgemmMixPlan& p)
{
    uint32_t tm = 16u;
    uint32_t tn = 16u;
    SgemmSelectGeneralTiles(ctx, p, tm, tn);
    uint32_t tk = 64u;
    if (ctx.k <= 16u) {
        tk = 16u;
    } else if (ctx.k <= 32u) {
        tk = 32u;
    } else if (tm <= 64u && tn <= 64u && p.kStripe >= 96u) {
        tk = 128u;
    }
    const uint32_t mTiles = (ctx.m + tm - 1u) / tm;
    const uint32_t nTiles = (ctx.n + tn - 1u) / tn;
    bool useStreamK = false;
    const uint32_t blocks = SgemmFinalizeGeneralBlocks(
        ctx, p, p.effB * mTiles * nTiles, (ctx.k + tk - 1u) / tk, useStreamK);
    const bool overlapEpi = (!useStreamK && !p.useKStripe && ctx.scaleSum != 0);
    const uint32_t flags = p.flags | (static_cast<uint32_t>(overlapEpi) << 9) |
        (static_cast<uint32_t>(useStreamK) << 10);
    const uint64_t needWs = CalcMixWsBytes(ctx, p, blocks, tm, tn, useStreamK, 1u);
    return SgemmRunWsKernel(
        ctx, aclrtlaunch_sgemm_general_mix_kernel, blocks, needWs,
        PackMixP1(tm, tn, tk, mTiles, nTiles, p.batchChunk, 1u), PackMixP2(p.kStripe, flags));
}

static bool SgemmTryFastSpecializedPaths(const SgemmDispatchCtx& ctx, int32_t& outRc)
{
    using TryFn = bool (*)(const SgemmDispatchCtx&, int32_t&);
    static const TryFn kDispatchOrder[] = {
        SgemmTryScalar1x1,
        SgemmTryK1,
        SgemmTryTiny1Blk64,
        SgemmTryTinyMix11Ehi,
        SgemmTryTinyCubeEhiV21,
        SgemmTryTinyLeanNN,
        SgemmTryPrivK64Db,
        SgemmTryLeanK2Db,
        SgemmTryLean1Shot,
        SgemmTryAtomicSkEhi,
        SgemmTryNarrowPaths,
        SgemmTrySplitK16Mix11,
        SgemmTryPrivFast,
        SgemmTryCoop1024S3Mix11,
        SgemmTryCoop512Mix11,
        SgemmTryCoopKSlice,
    };
    for (TryFn fn : kDispatchOrder) {
        if (fn(ctx, outRc)) {
            return true;
        }
    }
    return false;
}

}  // namespace sgemm_host

extern "C" int32_t aclnnSgemmFp16Cube(
    void* a, void* b, void* c,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t sA, int64_t sB,
    bool transposeA, bool transposeB,
    int64_t availableCoreNum, void* stream)
{
    if (!sgemm_host::SgemmValidateParams(a, b, c, stream, batch, m, n, k, sA, sB, availableCoreNum)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const sgemm_host::SgemmDispatchCtx ctx = sgemm_host::SgemmBuildCtx(
        a, b, c, stream, batch, m, n, k, sA, sB, transposeA, transposeB, availableCoreNum);
    int32_t outRc = ACL_SUCCESS;
    if (sgemm_host::SgemmTryFastSpecializedPaths(ctx, outRc)) {
        return outRc;
    }
    const sgemm_host::SgemmMixPlan plan = sgemm_host::SgemmBuildMixPlan(ctx);
    if (sgemm_host::SgemmTrySuperMix(ctx, plan, outRc)) {
        return outRc;
    }
    return sgemm_host::SgemmLaunchGeneralMix(ctx, plan);
}
