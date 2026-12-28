/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_host.h"

#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_cg_noop_k(uint32_t blockDim, aclrtStream stream, void* out);
uint32_t aclrtlaunch_cg_z_1x1_k(uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* out);
uint32_t aclrtlaunch_cg_z_1d_row1_k(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_z_1d_vec_k(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_z_w1_k(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_z_row1_33_k(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_k_row1_scalar(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_k_p2_33(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_k_4wayc_v4(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_k_compact64_v4(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_k_small_soa(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_k_micro_exact(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path, void* out, uint64_t pk);
uint32_t aclrtlaunch_cg_cube_mix_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* w, void* path,
    void* out, void* wsBase, uint64_t pk);
}

namespace {

constexpr uint32_t kMaxClusters = 28U;
constexpr uint32_t kAivMetaBytes = 256U;
constexpr uint32_t kAivRowBytes = 4096U * 4U;
constexpr uint32_t kClusterWsBytes = 262144U;
constexpr uint32_t kWsP0GlobBytes = 25088U;
constexpr int64_t kMaxRows = 0x7FFFFFFLL;

struct CgtpLaunchCtx {
    void* a;
    void* b;
    void* w;
    void* path;
    void* out;
    aclrtStream stream;
    uint64_t rowsU;
    int64_t numPaths;
    int64_t ca;
    int64_t cb;
    int64_t wm;
    int64_t outWidth;
    int64_t availableCoreNum;
    uint32_t maxAiv;
    uint64_t pkSm;
};

inline int32_t ToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

bool ValidateCoreAndAngular(int64_t l1, int64_t l2, int64_t availableCoreNum, void* stream)
{
    if (!stream || availableCoreNum <= 0) {
        return false;
    }
    return l1 >= 0 && l1 <= 3 && l2 >= 0 && l2 <= 3;
}

bool ValidateShapesAndWidths(int64_t rows, int64_t numPaths, int64_t wm, int64_t outWidth)
{
    if (rows < 0 || rows > kMaxRows || numPaths < 0 || numPaths > 128) {
        return false;
    }
    if (wm < 1 || wm > 9 || (wm % 2) != 1 || outWidth < 0 || outWidth > 25) {
        return false;
    }
    if ((numPaths == 0 && outWidth != 0) || (numPaths > 0 && outWidth == 0)) {
        return false;
    }
    return true;
}

bool ValidateDevicePointers(void* a, void* b, void* w, void* path, void* out, int64_t rows, int64_t numPaths)
{
    if (rows == 0) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    if (numPaths > 0 && (!w || !path || !out)) {
        return false;
    }
    return true;
}

uint64_t PackSmallKey(uint64_t rowsU, int64_t numPaths, int64_t ca, int64_t cb, int64_t wm, int64_t outWidth)
{
    return (rowsU & 0xFFFFULL) |
           (static_cast<uint64_t>(numPaths & 0xFF) << 16) |
           (static_cast<uint64_t>(ca & 0xF) << 24) |
           (static_cast<uint64_t>(cb & 0xF) << 28) |
           (static_cast<uint64_t>(wm & 0xF) << 32) |
           (static_cast<uint64_t>(outWidth & 0xFF) << 36);
}

bool IsRow1Fast33(const CgtpLaunchCtx& ctx)
{
    if (ctx.ca != 3 || ctx.cb != 3 || ctx.numPaths > 2 || ctx.wm > 5) {
        return false;
    }
    if (ctx.outWidth == ctx.wm) {
        return true;
    }
    const int64_t diff = ctx.outWidth - ctx.wm;
    return ctx.numPaths == 2 && (diff == 1 || diff == 3);
}

int32_t DispatchRow1Small(const CgtpLaunchCtx& ctx)
{
    if (ctx.ca == 1 && ctx.cb == 1 && ctx.numPaths == 1 && ctx.wm == 1 && ctx.outWidth == 1) {
        return ToAclStatus(aclrtlaunch_cg_z_1x1_k(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.out));
    }
    if (ctx.ca != ctx.cb && ctx.outWidth == 3 && ctx.wm == 3) {
        const uint64_t pk = static_cast<uint64_t>(ctx.numPaths) | (static_cast<uint64_t>(ctx.ca) << 8);
        return ToAclStatus(aclrtlaunch_cg_z_1d_row1_k(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.out, pk));
    }
    if (ctx.ca == 3 && ctx.cb == 3 && ctx.outWidth == 1 && ctx.wm == 1) {
        const uint64_t pk = 1ULL | (static_cast<uint64_t>(ctx.numPaths) << 8);
        return ToAclStatus(aclrtlaunch_cg_z_w1_k(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.out, pk));
    }
    if (IsRow1Fast33(ctx)) {
        const uint64_t pk = static_cast<uint64_t>(ctx.numPaths) |
                            (static_cast<uint64_t>(ctx.wm) << 8) |
                            (static_cast<uint64_t>(ctx.outWidth) << 16);
        return ToAclStatus(
            aclrtlaunch_cg_z_row1_33_k(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, pk));
    }
    return ToAclStatus(
        aclrtlaunch_cg_k_row1_scalar(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, ctx.pkSm));
}

bool TryDispatchTinyVec(const CgtpLaunchCtx& ctx, int32_t& status)
{
    if (ctx.rowsU < 2ULL || ctx.rowsU > 64ULL || ctx.ca > 3 || ctx.cb > 3 || ctx.numPaths > 4) {
        return false;
    }
    if (ctx.ca != ctx.cb && ctx.outWidth == 3 && ctx.wm == 3) {
        const uint64_t pk = ctx.rowsU | (static_cast<uint64_t>(ctx.numPaths) << 8) |
                            (static_cast<uint64_t>(ctx.ca) << 16);
        status = ToAclStatus(aclrtlaunch_cg_z_1d_vec_k(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.out, pk));
        return true;
    }
    if (ctx.ca == 3 && ctx.cb == 3 && ctx.outWidth == 1 && ctx.wm == 1) {
        const uint64_t pk = ctx.rowsU | (static_cast<uint64_t>(ctx.numPaths) << 8);
        status = ToAclStatus(aclrtlaunch_cg_z_w1_k(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.out, pk));
        return true;
    }
    return false;
}

bool TryDispatchSmall33Compact(const CgtpLaunchCtx& ctx, int32_t& status)
{
    if (ctx.rowsU <= 64ULL) {
        uint32_t blk4 = static_cast<uint32_t>((ctx.rowsU + 15ULL) / 16ULL);
        blk4 = (blk4 < 1U) ? 1U : ((blk4 > ctx.maxAiv) ? ctx.maxAiv : blk4);
        if (static_cast<uint64_t>(blk4) * 16ULL >= ctx.rowsU) {
            const uint32_t bR = static_cast<uint32_t>(ctx.rowsU / blk4);
            const uint32_t rm = static_cast<uint32_t>(ctx.rowsU % blk4);
            const uint64_t pk4 = ctx.pkSm | (static_cast<uint64_t>(bR & 0xFFU) << 44) |
                                 (static_cast<uint64_t>(rm & 0xFFU) << 52);
            status = ToAclStatus(
                aclrtlaunch_cg_k_4wayc_v4(blk4, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, pk4));
            return true;
        }
    }
    uint32_t blk64 = static_cast<uint32_t>((ctx.rowsU + 63ULL) / 64ULL);
    if (blk64 < 1U) {
        blk64 = 1U;
    }
    if (blk64 <= ctx.maxAiv) {
        const uint32_t step = static_cast<uint32_t>((ctx.rowsU + blk64 - 1ULL) / blk64);
        const uint64_t pk64 = ctx.rowsU | (static_cast<uint64_t>(ctx.numPaths) << 16) |
                              (static_cast<uint64_t>(ctx.wm) << 24) |
                              (static_cast<uint64_t>(ctx.outWidth) << 28) |
                              (static_cast<uint64_t>(step) << 32);
        status = ToAclStatus(
            aclrtlaunch_cg_k_compact64_v4(blk64, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, pk64));
        return true;
    }
    return false;
}

bool TryDispatchSmall33Fast(const CgtpLaunchCtx& ctx, int32_t& status)
{
    if (ctx.ca != 3 || ctx.cb != 3 || ctx.wm > 5 || ctx.outWidth < 2 || ctx.outWidth > 12) {
        return false;
    }
    if (ctx.numPaths == 1 && ctx.outWidth <= 9 && ctx.rowsU >= 2ULL && ctx.rowsU <= 32ULL) {
        status = ToAclStatus(
            aclrtlaunch_cg_k_p2_33(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, ctx.pkSm));
        return true;
    }
    if (ctx.numPaths > 48 || ctx.rowsU < 2ULL || ctx.rowsU > 1024ULL) {
        return false;
    }
    return TryDispatchSmall33Compact(ctx, status);
}

bool TryDispatchSmallSoaOrMicro(const CgtpLaunchCtx& ctx, int32_t& status)
{
    if (ctx.ca <= 3 && ctx.cb <= 3 && ctx.wm <= 5 && ctx.outWidth <= 16 && ctx.rowsU <= 512ULL) {
        uint32_t blocks = static_cast<uint32_t>((ctx.rowsU + 63ULL) / 64ULL);
        if (blocks < 1U) {
            blocks = 1U;
        }
        const uint32_t capBlk = (ctx.maxAiv < 16U) ? ctx.maxAiv : 16U;
        if (blocks == 8U && capBlk >= 9U) {
            blocks = 9U;
        }
        if (blocks > capBlk) {
            blocks = capBlk;
        }
        if ((ctx.rowsU + blocks - 1ULL) / blocks <= 64ULL) {
            status = ToAclStatus(
                aclrtlaunch_cg_k_small_soa(blocks, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, ctx.pkSm));
            return true;
        }
    }
    const uint64_t kDim = static_cast<uint64_t>(ctx.ca) * static_cast<uint64_t>(ctx.cb);
    const uint64_t wElems = static_cast<uint64_t>(ctx.numPaths) * static_cast<uint64_t>(ctx.wm) * kDim;
    if (ctx.rowsU <= 8ULL && wElems <= 512ULL && (ctx.rowsU * wElems) <= 512ULL) {
        status = ToAclStatus(
            aclrtlaunch_cg_k_micro_exact(1U, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, ctx.pkSm));
        return true;
    }
    return false;
}

uint32_t ResolveCubeClusters(uint64_t rowsU, int64_t availableCoreNum)
{
    static int64_t cachedHwAic = 0;
    if (cachedHwAic <= 0) {
        int32_t curDev = 0;
        int64_t hw = 0;
        if (aclrtGetDevice(&curDev) == ACL_SUCCESS &&
            aclrtGetDeviceInfo(curDev, ACL_DEV_ATTR_AICORE_CORE_NUM, &hw) == ACL_SUCCESS && hw > 0) {
            cachedHwAic = hw;
        }
        if (cachedHwAic <= 0) {
            cachedHwAic = 20;
        }
    }
    const int64_t physAic = availableCoreNum < cachedHwAic ? availableCoreNum : cachedHwAic;
    uint32_t cubeCap = static_cast<uint32_t>(physAic > kMaxClusters ? kMaxClusters : physAic);
    if (cubeCap < 1U) {
        cubeCap = 1U;
    }
    uint32_t wantClusters = static_cast<uint32_t>((rowsU + 255ULL) / 256ULL);
    if (wantClusters < 1U) {
        wantClusters = 1U;
    }
    if (wantClusters > cubeCap) {
        wantClusters = cubeCap;
    }
    if (wantClusters == 8U || wantClusters == 16U) {
        wantClusters = (wantClusters < cubeCap) ? (wantClusters + 1U) : (wantClusters - 1U);
    }
    if (wantClusters > static_cast<uint32_t>(rowsU)) {
        wantClusters = static_cast<uint32_t>(rowsU);
    }
    return wantClusters;
}

int32_t DispatchCubeMix(const CgtpLaunchCtx& ctx)
{
    const uint32_t wantClusters = ResolveCubeClusters(ctx.rowsU, ctx.availableCoreNum);
    const uint32_t numAiv = wantClusters * 2U;
    const size_t wsBytes = static_cast<size_t>(wantClusters) * static_cast<size_t>(kClusterWsBytes) +
                           static_cast<size_t>(numAiv) * (static_cast<size_t>(kAivMetaBytes) +
                                                          static_cast<size_t>(kAivRowBytes)) +
                           static_cast<size_t>(kWsP0GlobBytes);
    void* wsDev = nullptr;
    const aclError mallocRet = aclrtMalloc(&wsDev, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (mallocRet != ACL_SUCCESS || !wsDev) {
        return static_cast<int32_t>(mallocRet != ACL_SUCCESS ? mallocRet : ACL_ERROR_BAD_ALLOC);
    }
    const uint64_t pkCube = (ctx.rowsU & 0x7FFFFFFULL) |
                            (static_cast<uint64_t>(ctx.numPaths & 0xFF) << 27) |
                            (static_cast<uint64_t>(ctx.ca & 0xF) << 35) |
                            (static_cast<uint64_t>(ctx.cb & 0xF) << 39) |
                            (static_cast<uint64_t>(ctx.wm & 0xF) << 43) |
                            (static_cast<uint64_t>(ctx.outWidth & 0xFF) << 47);
    const uint32_t rc = aclrtlaunch_cg_cube_mix_kernel(
        wantClusters, ctx.stream, ctx.a, ctx.b, ctx.w, ctx.path, ctx.out, wsDev, pkCube);
    const aclError syncRet = aclrtSynchronizeStream(ctx.stream);
    (void)aclrtFree(wsDev);
    if (rc != 0U) {
        return static_cast<int32_t>(rc);
    }
    return syncRet == ACL_SUCCESS ? ACL_SUCCESS : static_cast<int32_t>(syncRet);
}

}  // namespace

extern "C" int32_t aclnnCgTensorProduct(
    void* a, void* b, void* w, void* path, void* out,
    int64_t rows, int64_t numPaths, int64_t l1, int64_t l2,
    int64_t wm, int64_t outWidth, int64_t availableCoreNum, void* stream)
{
    if (!ValidateCoreAndAngular(l1, l2, availableCoreNum, stream) ||
        !ValidateShapesAndWidths(rows, numPaths, wm, outWidth) ||
        !ValidateDevicePointers(a, b, w, path, out, rows, numPaths)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto aclStream = reinterpret_cast<aclrtStream>(stream);
    if (rows == 0 || numPaths == 0) {
        return ToAclStatus(aclrtlaunch_cg_noop_k(1U, aclStream, out));
    }
    const int64_t ca = 2 * l1 + 1;
    const int64_t cb = 2 * l2 + 1;
    const uint64_t rowsU = static_cast<uint64_t>(rows);
    const uint32_t maxAiv = static_cast<uint32_t>(availableCoreNum > 20 ? 20 : (availableCoreNum < 1 ? 1 : availableCoreNum));
    const CgtpLaunchCtx ctx = {
        a, b, w, path, out, aclStream, rowsU, numPaths, ca, cb, wm, outWidth,
        availableCoreNum, maxAiv, PackSmallKey(rowsU, numPaths, ca, cb, wm, outWidth)
    };
    if (rowsU == 1ULL && ca <= 3 && cb <= 3 && numPaths <= 4) {
        return DispatchRow1Small(ctx);
    }
    int32_t status = ACL_SUCCESS;
    if (TryDispatchTinyVec(ctx, status) || TryDispatchSmall33Fast(ctx, status) ||
        TryDispatchSmallSoaOrMicro(ctx, status)) {
        return status;
    }
    return DispatchCubeMix(ctx);
}
