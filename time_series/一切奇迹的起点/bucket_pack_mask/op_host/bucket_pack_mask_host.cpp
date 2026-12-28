/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "bucket_pack_mask_host.h"
#include "aclrtlaunch_bucket_pack_mask_kernel.h"

namespace qiji_bp_host {

namespace {

static constexpr int64_t kBpStreamTile = 53248LL;

union BpFloatBits {
    float f;
    uint32_t u;
};

bool BpMulSafe(int64_t a, int64_t b, int64_t& out)
{
    return !__builtin_mul_overflow(a, b, &out);
}

bool BpPageSafeCeil32(uintptr_t addr, int64_t bytes)
{
    if (bytes <= 0 || (addr & 31u) != 0u) {
        return false;
    }
    const uintptr_t tail = addr + static_cast<uintptr_t>(bytes) - 1u;
    const uintptr_t pad = addr + static_cast<uintptr_t>((bytes + 31) & ~31LL) - 1u;
    return ((bytes & 31) == 0) || (((tail ^ pad) >> 12) == 0u);
}

bool BpFastO64Ok(uintptr_t offAddr, int64_t bsz, int64_t maxB)
{
    int64_t bytes = 0;
    if (bsz > maxB || !BpMulSafe(bsz + 1, 4, bytes)) {
        return false;
    }
    return BpPageSafeCeil32(offAddr, bytes);
}

uint16_t BpBoundU16(int64_t v, int64_t lim)
{
    if (v <= 0) {
        return 0u;
    }
    return static_cast<uint16_t>((v > lim) ? lim : v);
}

int64_t BpSingleDieAiv(int64_t hintCores)
{
    int64_t v = (hintCores > 0) ? hintCores : 1;
#ifndef ASCENDC_CPU_DEBUG
    int32_t dev = 0;
    int64_t hw = 0;
    if (aclrtGetDevice(&dev) == ACL_ERROR_NONE) {
        if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hw) ==
            ACL_ERROR_NONE) {
            if (hw > 0) {
                v = hw;
            }
        }
    }
#endif
    const int64_t dieV = (v >= 32) ? (v >> 1) : v;
    return (dieV > 0) ? dieV : 1;
}

uint16_t BpFloatToHalfBits(uint32_t raw)
{
    const uint32_t sign = (raw >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((raw >> 23) & 0xFFu);
    const uint32_t frac = raw & 0x7FFFFFu;
    if (exp == 255) {
        const uint32_t nanBits = (frac != 0u) ? ((frac >> 13) | 1u) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | nanBits);
    }
    const int32_t e = exp - 112;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t m = (frac | 0x800000u) >> (1 - e);
        return static_cast<uint16_t>(sign | ((m + 0x1000u + ((m >> 13) & 1u)) >> 13));
    }
    const uint32_t lo = (static_cast<uint32_t>(e) << 10) | (frac >> 13);
    const uint32_t rem = frac & 0x1FFFu;
    const uint32_t rnd = (rem > 0x1000u || (rem == 0x1000u && ((lo & 1u) != 0u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (lo + rnd));
}

bool BpValidateSpecs(const BpLaunchArgs& a)
{
    if (a.seqsSpec.rank != 2 || a.offsetsSpec.rank != 1 || a.packedSpec.rank != 3) {
        return false;
    }
    if (!a.seqsSpec.dims || !a.offsetsSpec.dims || !a.packedSpec.dims) {
        return false;
    }
    if (a.maskSpec.rank != 2 || a.inverseSpec.rank != 1 || a.capsSpec.rank != 1) {
        return false;
    }
    if (!a.maskSpec.dims || !a.inverseSpec.dims || !a.capsSpec.dims) {
        return false;
    }
    if (a.boundariesLen <= 0 || a.boundariesLen > kBpMaxBoundTable || !a.boundaries) {
        return false;
    }
    return true;
}

bool BpValidatePointers(const BpLaunchArgs& a, int64_t rows, int64_t ng, int64_t cap)
{
    if (!a.offsets || !a.inverse) {
        return false;
    }
    if (rows > 0 && !a.seqs) {
        return false;
    }
    if (ng > 0 && cap > 0 && (!a.packed || !a.mask || !a.caps)) {
        return false;
    }
    return true;
}

bool BpValidateShapesAndPtrs(const BpLaunchArgs& a)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t cols = a.seqsSpec.dims[1];
    const int64_t batch = a.offsetsSpec.dims[0] - 1;
    const int64_t ng = a.packedSpec.dims[0];
    const int64_t cap = a.packedSpec.dims[1];
    if (rows < 0 || cols <= 0 || batch <= 0 || ng < 0 || cap < 0) {
        return false;
    }
    if (a.packedSpec.dims[2] != cols || a.maskSpec.dims[0] != ng || a.maskSpec.dims[1] != cap) {
        return false;
    }
    if (a.inverseSpec.dims[0] != batch || a.capsSpec.dims[0] != ng) {
        return false;
    }
    return BpValidatePointers(a, rows, ng, cap);
}

bool BpCheckByteOverflow(
    int64_t rows, int64_t cols, int64_t ng, int64_t cap, int64_t esz, int64_t& pbytes)
{
    int64_t rc = 0;
    int64_t gcap = 0;
    int64_t gcapCols = 0;
    int64_t outBytes = 0;
    if (!BpMulSafe(rows, cols, rc) || !BpMulSafe(rc, esz, pbytes)) {
        return false;
    }
    if (!BpMulSafe(ng, cap, gcap) || !BpMulSafe(gcap, cols, gcapCols)) {
        return false;
    }
    return BpMulSafe(gcapCols, esz, outBytes);
}

BpHostRoute BpClassifySingleGroup(const BpLaunchArgs& a, int64_t pbytes, int64_t singleDie)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t batch = a.offsetsSpec.dims[0] - 1;
    const int64_t cap = a.packedSpec.dims[1];
    const uintptr_t sp = reinterpret_cast<uintptr_t>(a.seqs);
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    const uintptr_t mp = reinterpret_cast<uintptr_t>(a.mask);
    if (pbytes <= 16384 && batch <= 63 && rows <= 64) {
        if (((pbytes & 3) == 0) && BpPageSafeCeil32(sp, pbytes) && ((pp & 3u) == 0u)) {
            return BpHostRoute::kBpHostIdentCompact;
        }
    }
    const int64_t sdMix = (singleDie + 1) >> 1;
    const int64_t gridAiv = ((sdMix > 0) ? sdMix : 1) * 2;
    int64_t minStream = 0;
    if (BpMulSafe(gridAiv, kBpStreamTile, minStream) && pbytes >= minStream) {
        if (((pbytes & 31) == 0) && batch <= 4000 && cap <= 0xFFFFFFLL) {
            if ((((sp | pp | mp) & 31u) == 0u)) {
                return BpHostRoute::kBpHostStream52K;
            }
        }
    }
    return BpHostRoute::kBpHostUniversal;
}

bool BpCanUseDropOne(const BpLaunchArgs& a, bool rowU32, int64_t cols32)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t batch = a.offsetsSpec.dims[0] - 1;
    const int64_t ng = a.packedSpec.dims[0];
    const int64_t cap = a.packedSpec.dims[1];
    const uintptr_t sp = reinterpret_cast<uintptr_t>(a.seqs);
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    if (!rowU32 || ng != 1 || rows <= 0 || batch > 63) {
        return false;
    }
    if (cap > 64 || rows > 65535 || cols32 > 65535 || (((sp | pp) & 3u) != 0u)) {
        return false;
    }
    const int64_t inB = rows * cols32 * 4;
    const int64_t outB = cap * cols32 * 4;
    return (inB <= 16384) && (outB <= 256) && BpPageSafeCeil32(sp, inB);
}

bool BpDualFitsUbuf(const BpLaunchArgs& a, int64_t pbytes, int64_t outB)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t cols = a.seqsSpec.dims[1];
    const int64_t cap = a.packedSpec.dims[1];
    const uintptr_t sp = reinterpret_cast<uintptr_t>(a.seqs);
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    if (rows > 65535 || cols > 65535 || cap > 16 || outB > 256) {
        return false;
    }
    return (pbytes <= 16384) && BpPageSafeCeil32(sp, pbytes) && ((pp & 3u) == 0u);
}

BpHostRoute BpClassifyDual(
    const BpLaunchArgs& a, int64_t pbytes, int64_t esz, bool isF16, bool rowU32)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t cols = a.seqsSpec.dims[1];
    const int64_t batch = a.offsetsSpec.dims[0] - 1;
    const int64_t ng = a.packedSpec.dims[0];
    const int64_t cap = a.packedSpec.dims[1];
    const uintptr_t mp = reinterpret_cast<uintptr_t>(a.mask);
    if (ng != 2 || a.boundariesLen != 2 || rows <= 0 || batch > 63) {
        return BpHostRoute::kBpHostUniversal;
    }
    const int64_t outB = 2 * cap * cols * esz;
    if (!BpDualFitsUbuf(a, pbytes, outB)) {
        return BpHostRoute::kBpHostUniversal;
    }
    if (rowU32) {
        return BpHostRoute::kBpHostDualU32;
    }
    if (isF16 && ((outB & 3) == 0) && (((2 * cap) & 3) == 0) && ((mp & 3u) == 0u)) {
        return BpHostRoute::kBpHostDualF16;
    }
    return BpHostRoute::kBpHostUniversal;
}

bool BpCanUseQuad(const BpLaunchArgs& a, bool rowU32, int64_t cols32)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t batch = a.offsetsSpec.dims[0] - 1;
    const int64_t ng = a.packedSpec.dims[0];
    const int64_t cap = a.packedSpec.dims[1];
    const uintptr_t sp = reinterpret_cast<uintptr_t>(a.seqs);
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    if (!rowU32 || ng != a.boundariesLen || a.boundariesLen > 4 || rows <= 0) {
        return false;
    }
    if (batch > 63 || rows > 255 || cols32 > 255 || cap > 63) {
        return false;
    }
    if (ng * cap > 64 || (((sp | pp) & 3u) != 0u)) {
        return false;
    }
    const int64_t inB = rows * cols32 * 4;
    const int64_t outB = ng * cap * cols32 * 4;
    return (inB <= 16384) && (outB <= 32768) && BpPageSafeCeil32(sp, inB);
}

BpHostRoute BpClassifyRoute(
    const BpLaunchArgs& a, int64_t pbytes, int64_t esz, bool isF16,
    bool rowU32, int64_t cols32, int64_t singleDie)
{
    const int64_t rows = a.seqsSpec.dims[0];
    const int64_t batch = a.offsetsSpec.dims[0] - 1;
    const int64_t ng = a.packedSpec.dims[0];
    const int64_t cap = a.packedSpec.dims[1];
    if (ng == 0) {
        return (batch <= 64) ? BpHostRoute::kBpHostZeroTiny : BpHostRoute::kBpHostZeroWide;
    }
    if (cap == 0) {
        return BpHostRoute::kBpHostNone;
    }
    if (ng == 1 && cap == rows && rows > 0) {
        const BpHostRoute r = BpClassifySingleGroup(a, pbytes, singleDie);
        if (r != BpHostRoute::kBpHostUniversal) {
            return r;
        }
    }
    if (BpCanUseDropOne(a, rowU32, cols32)) {
        return BpHostRoute::kBpHostDropOneMix;
    }
    const BpHostRoute dualR = BpClassifyDual(a, pbytes, esz, isF16, rowU32);
    if (dualR != BpHostRoute::kBpHostUniversal) {
        return dualR;
    }
    if (BpCanUseQuad(a, rowU32, cols32)) {
        return BpHostRoute::kBpHostQuadU32;
    }
    return BpHostRoute::kBpHostUniversal;
}

void BpFillCompactOrDrop(
    const BpLaunchArgs& a, BpHostRoute route, int64_t cols32, BpDispatchTiling& t)
{
    const uintptr_t offAddr = reinterpret_cast<uintptr_t>(a.offsets);
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    const uintptr_t mp = reinterpret_cast<uintptr_t>(a.mask);
    if (route == BpHostRoute::kBpHostIdentCompact) {
        const int64_t pb = t.rows * t.cols * t.esz;
        const uint32_t fD = (((pb & 31) == 0) && ((pp & 31u) == 0u)) ? 1u : 0u;
        const uint32_t fM = (((t.rows & 3) == 0) && ((mp & 3u) == 0u)) ? 2u : 0u;
        const uint32_t fO = BpFastO64Ok(offAddr, t.batch, 7) ? 8u : 0u;
        t.sw = static_cast<uint64_t>(static_cast<uint32_t>(pb)) |
               (static_cast<uint64_t>(static_cast<uint32_t>(t.rows)) << 32) |
               (static_cast<uint64_t>(fD | fM | fO) << 48) |
               (static_cast<uint64_t>(static_cast<uint32_t>(t.batch)) << 56);
        return;
    }
    t.lim = BpBoundU16(a.boundaries[a.boundariesLen - 1], t.rows);
    const uint32_t fO = BpFastO64Ok(offAddr, t.batch, 5) ? 8u : 0u;
    t.sw = static_cast<uint64_t>(t.cap & 0xFFFFu) |
           (static_cast<uint64_t>(fO) << 16) |
           (static_cast<uint64_t>(cols32 & 0xFFFFu) << 24) |
           (static_cast<uint64_t>(t.rows & 0xFFFFu) << 40) |
           (static_cast<uint64_t>(t.batch & 0xFFu) << 56);
}

void BpFillDualOrQuad(
    const BpLaunchArgs& a, BpHostRoute route, int64_t cols32, BpDispatchTiling& t)
{
    const uintptr_t offAddr = reinterpret_cast<uintptr_t>(a.offsets);
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    const uintptr_t mp = reinterpret_cast<uintptr_t>(a.mask);
    if (route == BpHostRoute::kBpHostDualU32 || route == BpHostRoute::kBpHostDualF16) {
        const bool half = (route == BpHostRoute::kBpHostDualF16);
        const int64_t ncEff = half ? t.cols : cols32;
        const int64_t outB = 2 * t.cap * t.cols * t.esz;
        const uint32_t fD = (((outB & 31) == 0) && ((pp & 31u) == 0u)) ? 2u : 0u;
        const uint32_t fM = ((((2 * t.cap) & 3) == 0) && ((mp & 3u) == 0u)) ? 4u : 0u;
        const uint32_t fO = BpFastO64Ok(offAddr, t.batch, 4) ? 8u : 0u;
        t.sw = static_cast<uint64_t>(t.cap & 0xFFFFu) |
               (static_cast<uint64_t>(fD | fM | fO) << 16) |
               (static_cast<uint64_t>(ncEff & 0xFFFFu) << 24) |
               (static_cast<uint64_t>(t.rows & 0xFFFFu) << 40) |
               (static_cast<uint64_t>(t.batch & 0xFFu) << 56);
        t.lp = static_cast<uint64_t>(BpBoundU16(a.boundaries[0], t.rows)) |
               (static_cast<uint64_t>(BpBoundU16(a.boundaries[1], t.rows)) << 16) |
               (static_cast<uint64_t>(t.pad32) << 32);
        return;
    }
    t.gw = static_cast<uint64_t>(t.batch) |
           (static_cast<uint64_t>(t.cap) << 6) |
           (static_cast<uint64_t>(t.ng - 1) << 12) |
           (static_cast<uint64_t>(t.rows) << 16) |
           (static_cast<uint64_t>(cols32) << 24) |
           (static_cast<uint64_t>(t.pad32) << 32);
    t.ew = 0;
    for (int64_t k = 0; k < 4; ++k) {
        const uint64_t e =
            (k < a.boundariesLen) ? static_cast<uint64_t>(BpBoundU16(a.boundaries[k], t.rows)) : 0ULL;
        t.ew |= (e << (k * 16));
    }
}

void BpFillWideRouteWords(
    const BpLaunchArgs& a, BpHostRoute route, int64_t pbytes, int64_t singleDie,
    BpDispatchTiling& t)
{
    if (route == BpHostRoute::kBpHostZeroTiny || route == BpHostRoute::kBpHostNone) {
        t.workers = 1;
        t.blockDim = 1;
        return;
    }
    if (route == BpHostRoute::kBpHostZeroWide) {
        int64_t wk = (t.batch + 4095) / 4096;
        if (wk < 1) {
            wk = 1;
        }
        if (wk > singleDie) {
            wk = singleDie;
        }
        t.workers = wk;
        t.blockDim = static_cast<uint32_t>(wk);
        return;
    }
    if (route == BpHostRoute::kBpHostStream52K) {
        const int64_t sdMix = (singleDie + 1) >> 1;
        const int64_t wk = ((sdMix > 0) ? sdMix : 1) * 2;
        t.workers = wk;
        t.blockDim = static_cast<uint32_t>(wk);
        t.sw = static_cast<uint64_t>(t.batch) | (static_cast<uint64_t>(t.cap) << 16);
        t.lp = static_cast<uint64_t>(pbytes);
        return;
    }
    const uintptr_t pp = reinterpret_cast<uintptr_t>(a.packed);
    const uintptr_t mp = reinterpret_cast<uintptr_t>(a.mask);
    int64_t wk = 1;
    const int64_t gbytes = t.cap * t.cols * t.esz;
    if (t.ng > 1 && ((t.cap & 63) == 0) && ((gbytes & 63) == 0)) {
        if ((((mp | pp) & 63u) == 0u)) {
            wk = (t.ng < singleDie) ? t.ng : singleDie;
        }
    }
    t.workers = wk;
    t.blockDim = static_cast<uint32_t>(wk);
}

void BpPopulateRoute(
    const BpLaunchArgs& a, BpHostRoute route, int64_t pbytes, int64_t cols32,
    int64_t singleDie, BpDispatchTiling& t)
{
    const int64_t twoWk = (singleDie >= 2) ? 2 : 1;
    if (route == BpHostRoute::kBpHostIdentCompact || route == BpHostRoute::kBpHostDropOneMix) {
        t.workers = twoWk;
        t.blockDim = static_cast<uint32_t>(twoWk);
        BpFillCompactOrDrop(a, route, cols32, t);
        return;
    }
    if (route == BpHostRoute::kBpHostDualU32 || route == BpHostRoute::kBpHostDualF16 ||
        route == BpHostRoute::kBpHostQuadU32) {
        t.workers = twoWk;
        t.blockDim = static_cast<uint32_t>(twoWk);
        BpFillDualOrQuad(a, route, cols32, t);
        return;
    }
    BpFillWideRouteWords(a, route, pbytes, singleDie, t);
}

}

uint32_t BpPackPadBits(float val, bool isF16)
{
    BpFloatBits fb = {};
    fb.f = val;
    if (!isF16) {
        return fb.u;
    }
    const uint32_t h = static_cast<uint32_t>(BpFloatToHalfBits(fb.u));
    return (h << 16) | h;
}

aclError aclnnBucketPackMaskGetWorkspaceSize(
    const BpLaunchArgs* args, uint64_t* workspaceSize, BpDispatchTiling* tilingOut)
{
    if (!args || !workspaceSize || !tilingOut) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!BpValidateSpecs(*args) || !BpValidateShapesAndPtrs(*args)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const bool isF16 = (args->seqsSpec.dtype == 1);
    const int64_t esz = isF16 ? 2 : 4;
    const int64_t rows = args->seqsSpec.dims[0];
    const int64_t cols = args->seqsSpec.dims[1];
    const int64_t batch = args->offsetsSpec.dims[0] - 1;
    const int64_t ng = args->packedSpec.dims[0];
    const int64_t cap = args->packedSpec.dims[1];
    int64_t pbytes = 0;
    if (!BpCheckByteOverflow(rows, cols, ng, cap, esz, pbytes)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const bool rowU32 = (!isF16) || ((cols & 1) == 0);
    const int64_t cols32 = isF16 ? (cols >> 1) : cols;
    const int64_t singleDie = BpSingleDieAiv(args->availableCoreNum);
    const BpHostRoute route = BpClassifyRoute(*args, pbytes, esz, isF16, rowU32, cols32, singleDie);

    BpDispatchTiling t = {};
    t.routeId = static_cast<int32_t>(route);
    t.esz = static_cast<int32_t>(esz);
    t.pad32 = BpPackPadBits(args->padValue, isF16);
    t.rows = rows;
    t.cols = cols;
    t.batch = batch;
    t.ng = ng;
    t.cap = cap;
    t.boundCount = args->boundariesLen;
    for (int64_t k = 0; k < args->boundariesLen; ++k) {
        t.bounds[k] = args->boundaries[k];
    }
    BpPopulateRoute(*args, route, pbytes, cols32, singleDie, t);
    *tilingOut = t;
    *workspaceSize = ((sizeof(BpDispatchTiling) + 63u) / 64u) * 64u;
    return ACL_SUCCESS;
}

aclError aclnnBucketPackMask(
    void* workspace, uint64_t workspaceSize, const BpDispatchTiling* tiling,
    const BpLaunchArgs* args, aclrtStream stream)
{
    if (!workspace || !tiling || !args || !stream) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (workspaceSize < sizeof(BpDispatchTiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (tiling->routeId == static_cast<int32_t>(BpHostRoute::kBpHostNone)) {
        return ACL_SUCCESS;
    }
    const aclError cpErr = aclrtMemcpyAsync(
        workspace, workspaceSize, tiling, sizeof(BpDispatchTiling),
        ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (cpErr != ACL_SUCCESS) {
        return cpErr;
    }
    const uint32_t ret = aclrtlaunch_bucket_pack_mask_kernel(
        tiling->blockDim, stream,
        const_cast<void*>(args->seqs), const_cast<void*>(args->offsets),
        args->packed, args->mask, args->inverse, args->caps, workspace);
    return (ret == 0u) ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

}
