/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "revin_norm_host.h"
#include "aclrtlaunch_revin_norm_kernel.h"
#include <cmath>
#include <limits>

namespace qiji_rn_host {

namespace {

union RnHostF32Union {
    uint32_t u;
    float f;
};

inline bool RnHostIsPow2Range(int64_t v, int64_t lo, int64_t hi)
{
    return (v >= lo) && (v <= hi) && ((v & (v - 1)) == 0);
}

inline bool RnHostIsAligned(int64_t v, int64_t align)
{
    return (v & (align - 1)) == 0;
}

inline uint32_t RnHostFloatToU32(float v)
{
    RnHostF32Union box;
    box.f = v;
    return box.u;
}

inline bool RnTrySmallRoutes(
    int64_t B, int64_t L, int64_t C, int64_t total, int64_t bcProd,
    uint32_t affU, bool affine, RnDispatchTiling* out)
{
    if (!affine && L >= 2 && L <= 3 && bcProd <= 8) {
        if (total <= 64) {
            out->routeId = RN_HOST_ROUTE_TINY_S23;
            out->packLo = (static_cast<uint64_t>(B) & 0xFFFFULL)
                | ((static_cast<uint64_t>(L) & 0xFFFFULL) << 16)
                | ((static_cast<uint64_t>(C) & 0xFFFFULL) << 32);
            out->blockDim = 1u;
            return true;
        }
    }
    bool smallC2 = !affine && (C == 2) && RnHostIsPow2Range(L, 8, 64) && (B <= 8);
    if (smallC2 && total <= 512 && (L > 8 || B <= 4)) {
        out->routeId = RN_HOST_ROUTE_SMALL_C2;
        out->packLo = (static_cast<uint64_t>(B) & 0xFFFFULL)
            | ((static_cast<uint64_t>(L) & 0xFFFFULL) << 16);
        out->blockDim = 1u;
        return true;
    }
    if (total <= 512 && bcProd <= 128 && C <= 64) {
        out->routeId = RN_HOST_ROUTE_SMALL_PACK;
        out->packLo = (static_cast<uint64_t>(B) & 0xFFFFULL)
            | ((static_cast<uint64_t>(L) & 0xFFFFULL) << 16)
            | ((static_cast<uint64_t>(C) & 0xFFFFULL) << 32)
            | (static_cast<uint64_t>(affU) << 48);
        out->blockDim = 1u;
        return true;
    }
    return false;
}

inline bool RnTryShortL3(
    int64_t B, int64_t L, int64_t C, int64_t dieCap, bool affine, RnDispatchTiling* out)
{
    if (affine || L != 3 || C != 2 || B < 256) {
        return false;
    }
    if (!RnHostIsAligned(B, 16)) {
        return false;
    }
    int64_t bChunks = B >> 4;
    int64_t nW = (bChunks < dieCap) ? bChunks : dieCap;
    if (nW <= 0) {
        return false;
    }
    int64_t baseC = bChunks / nW;
    int64_t remC = bChunks % nW;
    int64_t maxNb = (baseC + ((remC > 0) ? 1 : 0)) << 4;
    if (maxNb > 256) {
        return false;
    }
    out->routeId = RN_HOST_ROUTE_SHORT_L3C2;
    out->packLo = (static_cast<uint64_t>(nW) & 0xFFFFULL)
        | ((static_cast<uint64_t>(baseC) & 0xFFFFULL) << 16)
        | ((static_cast<uint64_t>(remC) & 0xFFFFULL) << 32);
    out->blockDim = static_cast<uint32_t>(nW);
    return true;
}

inline bool RnTryBatchC4(
    int64_t B, int64_t L, int64_t C, int64_t dieCap, uint32_t affU, RnDispatchTiling* out)
{
    if (C != 4 || B < 4 || !RnHostIsAligned(B, 4) || (B >> 1) > dieCap) {
        return false;
    }
    int64_t bEl = 0;
    if (__builtin_mul_overflow(L, static_cast<int64_t>(4), &bEl)) {
        return false;
    }
    if (bEl < 128 || bEl > 4096 || !RnHostIsAligned(bEl, 64)) {
        return false;
    }
    out->routeId = RN_HOST_ROUTE_BATCH_C4_FUSED;
    out->packLo = (static_cast<uint64_t>(B) & 0xFFFFULL)
        | ((static_cast<uint64_t>(L) & 0xFFFFULL) << 16)
        | (static_cast<uint64_t>(affU) << 48);
    out->blockDim = static_cast<uint32_t>(B >> 1);
    return true;
}

inline bool RnTryC1Rows512(
    int64_t B, int64_t L, int64_t C, int64_t capW, uint32_t affU, RnDispatchTiling* out)
{
    if (C != 1 || L != 512 || B < 16 || !RnHostIsAligned(B, 16)) {
        return false;
    }
    int64_t nChk = B >> 4;
    int64_t nW = (nChk < capW) ? nChk : capW;
    if (nW <= 0 || (((nChk + nW - 1) / nW) << 4) > 256) {
        return false;
    }
    out->routeId = RN_HOST_ROUTE_C1_ROWS512;
    out->packLo = static_cast<uint64_t>(static_cast<uint32_t>(B))
        | (static_cast<uint64_t>(nW) << 32)
        | (static_cast<uint64_t>(affU) << 40);
    out->blockDim = static_cast<uint32_t>(nW);
    return true;
}

inline bool RnTryLongLC64(
    int64_t B, int64_t L, int64_t C, int64_t capW, uint32_t affU, RnDispatchTiling* out)
{
    if (C != 64 || B < 1 || B > 8 || L < 512) {
        return false;
    }
    int64_t strips = capW / B;
    if (strips > 16) {
        strips = 16;
    }
    if (strips < 2) {
        return false;
    }
    int64_t minR = L / strips;
    int64_t maxR = (L + strips - 1) / strips;
    int64_t partWords = 0;
    if (__builtin_mul_overflow(B * strips, static_cast<int64_t>(128), &partWords)) {
        return false;
    }
    if (minR < 128 || maxR > 416 || partWords > ((maxR >> 2) * 64)) {
        return false;
    }
    out->routeId = RN_HOST_ROUTE_LONGL_C64;
    out->packLo = (static_cast<uint64_t>(B) & 0xFFFFULL)
        | ((static_cast<uint64_t>(L) & 0xFFFFULL) << 16)
        | (static_cast<uint64_t>(strips) << 32)
        | (static_cast<uint64_t>(affU) << 40);
    out->blockDim = static_cast<uint32_t>(B * strips);
    return true;
}

inline aclError RnSetGeneralRoute(
    int64_t B, int64_t L, int64_t C, int64_t avail, uint32_t affU, float eps, RnDispatchTiling* out)
{
    int64_t cChunks = (C + 63) >> 6;
    int64_t totalTasks = 0;
    if (__builtin_mul_overflow(B, cChunks, &totalTasks)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t cap = (avail > 20) ? 20 : avail;
    int64_t fb = (totalTasks < cap) ? totalTasks : cap;
    if (fb < 1) {
        fb = 1;
    }
    out->routeId = RN_HOST_ROUTE_GENERAL;
    out->packLo = static_cast<uint64_t>(static_cast<uint32_t>(B))
        | ((static_cast<uint64_t>(static_cast<uint32_t>(L)) & 0x7FFFFFFFULL) << 32)
        | (static_cast<uint64_t>(affU) << 63);
    out->packHi = static_cast<uint64_t>(static_cast<uint32_t>(C))
        | (static_cast<uint64_t>(RnHostFloatToU32(eps)) << 32);
    out->blockDim = static_cast<uint32_t>(fb);
    return ACL_SUCCESS;
}

inline bool RnValidateHostDims(
    int64_t B, int64_t L, int64_t C, float eps,
    int64_t& total, int64_t& bytes, int64_t& bcProd)
{
    if (B <= 0 || L <= 0 || C <= 0) {
        return false;
    }
    int64_t maxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (B > maxU32 || L > maxU32 || C > maxU32) {
        return false;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        return false;
    }
    int64_t blProd = 0;
    if (__builtin_mul_overflow(B, L, &blProd) || __builtin_mul_overflow(blProd, C, &total)) {
        return false;
    }
    if (__builtin_mul_overflow(total, static_cast<int64_t>(4), &bytes) || __builtin_mul_overflow(B, C, &bcProd)) {
        return false;
    }
    return true;
}

inline bool RnTrySpecializedHost(
    int64_t B, int64_t L, int64_t C, int64_t total, int64_t bcProd,
    int64_t dieCap, int64_t capW, uint32_t affU, bool affine, RnDispatchTiling* out)
{
    if (RnTrySmallRoutes(B, L, C, total, bcProd, affU, affine, out)) {
        return true;
    }
    if (RnTryShortL3(B, L, C, dieCap, affine, out)) {
        return true;
    }
    if (RnTryBatchC4(B, L, C, dieCap, affU, out)) {
        return true;
    }
    if (RnTryC1Rows512(B, L, C, capW, affU, out)) {
        return true;
    }
    return RnTryLongLC64(B, L, C, capW, affU, out);
}

inline int64_t RnComputeDieCap(int64_t avail)
{
    if (avail < 2) {
        return 1;
    }
    int64_t half = avail >> 1;
    return (half > 20) ? 20 : half;
}

inline int64_t RnComputeWorkerCap(int64_t bytes, int64_t avail, int64_t dieCap)
{
    if (bytes >= (1LL << 20) && bytes <= (16LL << 20)) {
        return dieCap;
    }
    return (avail > 40) ? 40 : avail;
}

}

aclError RnBuildDispatchTiling(
    int64_t batchSize, int64_t seqLen, int64_t channels,
    float eps, bool affine, int64_t availableCoreNum,
    RnDispatchTiling* tilingOut)
{
    int64_t total = 0;
    int64_t bytes = 0;
    int64_t bcProd = 0;
    if (tilingOut == nullptr || !RnValidateHostDims(batchSize, seqLen, channels, eps, total, bytes, bcProd)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t avail = (availableCoreNum > 0) ? availableCoreNum : 1;
    int64_t dieCap = RnComputeDieCap(avail);
    int64_t capW = RnComputeWorkerCap(bytes, avail, dieCap);
    uint32_t affU = affine ? 1u : 0u;
    *tilingOut = {
        0u, static_cast<uint32_t>(batchSize), static_cast<uint32_t>(seqLen),
        static_cast<uint32_t>(channels), affU, eps, 0ULL, 0ULL, 1u, 0u
    };
    if (seqLen == 1 && total <= 8192 && channels <= 256) {
        tilingOut->routeId = RN_HOST_ROUTE_LEN1;
        return ACL_SUCCESS;
    }
    if (eps > 0.0f && RnTrySpecializedHost(
            batchSize, seqLen, channels, total, bcProd, dieCap, capW, affU, affine, tilingOut)) {
        return ACL_SUCCESS;
    }
    return RnSetGeneralRoute(batchSize, seqLen, channels, avail, affU, eps, tilingOut);
}

}

extern "C" {

aclError aclnnRevinNormGetWorkspaceSize(
    const void* x, const int64_t* xShape, int64_t xDims,
    const void* gamma, const void* beta,
    float eps, bool affine,
    void* y, void* mean, void* stdOut,
    int64_t availableCoreNum,
    uint64_t* workspaceSize,
    qiji_rn_host::RnDispatchTiling* tilingOut)
{
    if (x == nullptr || xShape == nullptr || y == nullptr || mean == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (stdOut == nullptr || workspaceSize == nullptr || tilingOut == nullptr || xDims != 3) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (affine && (gamma == nullptr || beta == nullptr)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    aclError status = qiji_rn_host::RnBuildDispatchTiling(
        xShape[0], xShape[1], xShape[2], eps, affine, availableCoreNum, tilingOut);
    if (status != ACL_SUCCESS) {
        return status;
    }
    *workspaceSize = 64ULL;
    return ACL_SUCCESS;
}

aclError aclnnRevinNorm(
    void* workspace, uint64_t workspaceSize,
    const qiji_rn_host::RnDispatchTiling* tiling,
    const void* x, const void* gamma, const void* beta,
    void* y, void* mean, void* stdOut,
    aclrtStream stream)
{
    if (workspace == nullptr || tiling == nullptr || x == nullptr || y == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (mean == nullptr || stdOut == nullptr || stream == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (workspaceSize < sizeof(qiji_rn_host::RnDispatchTiling) || tiling->blockDim == 0u) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (tiling->affineFlag != 0u && (gamma == nullptr || beta == nullptr)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    aclError copyErr = aclrtMemcpyAsync(
        workspace, static_cast<size_t>(workspaceSize),
        tiling, sizeof(qiji_rn_host::RnDispatchTiling),
        ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (copyErr != ACL_SUCCESS) {
        return copyErr;
    }
    aclrtlaunch_revin_norm_kernel(
        tiling->blockDim, stream,
        const_cast<void*>(x), const_cast<void*>(gamma), const_cast<void*>(beta),
        y, mean, stdOut, workspace);
    return ACL_SUCCESS;
}

}
