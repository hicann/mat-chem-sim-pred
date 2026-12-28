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

#include <cmath>
#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_revin_v9_l1_tiny(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint32_t total);
uint32_t aclrtlaunch_revin_v9_l1_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint32_t B, uint32_t C, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_l1_aff(uint32_t blockDim, aclrtStream stream, void* x, void* beta, void* y, void* mean, void* sdout, uint32_t B, uint32_t C, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_tiny_l2_s1(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_l2_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_l2_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_l34_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_l34_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_dma_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_dma_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_c2l8_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_c2l8_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_c2p2_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_tiny_c2p2_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_l3c2_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint32_t B, uint64_t partInfo, float eps);
uint32_t aclrtlaunch_revin_v9_l3c2_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint32_t B, uint64_t partInfo, float eps);
uint32_t aclrtlaunch_revin_v9_l3c2_nc(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint32_t B, uint64_t partInfo, float eps, uint32_t aff);
uint32_t aclrtlaunch_revin_v9_small_l_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_small_l_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_c1_l512_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t partInfo, float eps);
uint32_t aclrtlaunch_revin_v9_c1_l512_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t partInfo, float eps);
uint32_t aclrtlaunch_revin_v9_c1_l512_nc(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t partInfo, float eps, uint32_t aff, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_c1_aligned_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_c1_aligned_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_pow2c_1b_noaff(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_pow2c_1b_aff(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blc, float eps);
uint32_t aclrtlaunch_revin_v9_pow2c_multi(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint32_t B, uint32_t L, uint32_t C, float eps, uint32_t affine, uint32_t cacheMode);
uint32_t aclrtlaunch_revin_v9_lsplit_c64_noaff_vec(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blkInfo, float eps);
uint32_t aclrtlaunch_revin_v9_lsplit_c64_aff_vec(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blkInfo, float eps);
uint32_t aclrtlaunch_revin_v9_lsplit_c64_noaff_mix(uint32_t blockDim, aclrtStream stream, void* x, void* y, void* mean, void* sdout, uint64_t blkInfo, float eps);
uint32_t aclrtlaunch_revin_v9_lsplit_c64_aff_mix(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint64_t blkInfo, float eps);
uint32_t aclrtlaunch_revin_v9_stream_2pass(uint32_t blockDim, aclrtStream stream, void* x, void* gamma, void* beta, void* y, void* mean, void* sdout, uint32_t B, uint32_t L, uint32_t C, float eps, uint32_t affine, uint32_t cacheMode);
}

namespace {

struct RevinDispatchCtx {
    void* x;
    void* gamma;
    void* beta;
    void* y;
    void* mean;
    void* stdOut;
    aclrtStream stream;
    uint32_t B;
    uint32_t L;
    uint32_t C;
    uint32_t aff;
    uint32_t coreCap;
    uint32_t outNCMode;
    uint64_t totalElems;
    uint64_t totalBytes;
    uint64_t blc;
    float eps;
    bool affine;
};

inline int64_t RevinQueryL2CacheBytes()
{
    static int64_t revinCachedL2 = 0;
    if (revinCachedL2 > 0) {
        return revinCachedL2;
    }
    int32_t devId = 0;
    int64_t val = 0;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS &&
        aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_L2_CACHE_SIZE, &val) == ACL_SUCCESS &&
        val > 0) {
        revinCachedL2 = val;
    } else {
        revinCachedL2 = 100663296LL;
    }
    return revinCachedL2;
}

inline int32_t RevinToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

inline bool RevinValidatePtrs(
    void* x, void* gamma, void* beta, void* y, void* mean, void* stdOut,
    bool affine, int64_t availableCoreNum, void* stream)
{
    if (!stream || availableCoreNum < 1 || !x || !y || !mean || !stdOut) {
        return false;
    }
    if (affine && (!gamma || !beta)) {
        return false;
    }
    return true;
}

inline bool RevinValidateShape(int64_t batch, int64_t seqLen, int64_t channels, float eps)
{
    if (batch < 1 || batch > 8192 || seqLen < 1 || seqLen > 4096 || channels < 1 || channels > 64) {
        return false;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        return false;
    }
    return batch * seqLen <= (1LL << 28) / channels;
}

inline RevinDispatchCtx RevinBuildCtx(
    void* x, void* gamma, void* beta, void* y, void* mean, void* stdOut,
    int64_t batch, int64_t seqLen, int64_t channels, float eps, bool affine,
    int64_t availableCoreNum, void* stream)
{
    const uint32_t B = static_cast<uint32_t>(batch);
    const uint32_t L = static_cast<uint32_t>(seqLen);
    const uint32_t C = static_cast<uint32_t>(channels);
    const uint32_t maxCores = static_cast<uint32_t>(availableCoreNum);
    const uint32_t singleWave = (maxCores > 20u) ? 20u : maxCores;
    const uint64_t totalElems = static_cast<uint64_t>(B) * static_cast<uint64_t>(L) * static_cast<uint64_t>(C);
    const uint64_t totalBytes = totalElems * 4ULL;
    const uint64_t l2Bytes = static_cast<uint64_t>(RevinQueryL2CacheBytes());
    const uint32_t coreCap = (totalBytes >= (24ULL << 20)) ? maxCores : singleWave;
    const uint32_t outNCMode = ((totalBytes * 2ULL) > (l2Bytes * 7ULL / 8ULL)) ? 1u : 0u;
    const uint64_t blc = (static_cast<uint64_t>(B) << 32) |
                         ((static_cast<uint64_t>(L) & 0xFFFFULL) << 16) |
                         (static_cast<uint64_t>(C) & 0xFFFFULL);
    return {x, gamma, beta, y, mean, stdOut, reinterpret_cast<aclrtStream>(stream),
            B, L, C, affine ? 1u : 0u, coreCap, outNCMode, totalElems, totalBytes, blc, eps, affine};
}

inline int32_t RevinLaunchL1(const RevinDispatchCtx& c)
{
    if (!c.affine && c.totalElems <= 8192ULL) {
        return RevinToAclStatus(aclrtlaunch_revin_v9_l1_tiny(
            1u, c.stream, c.x, c.y, c.mean, c.stdOut, static_cast<uint32_t>(c.totalElems)));
    }
    uint32_t blocks = 1u;
    if (c.totalBytes > 4096ULL) {
        uint64_t want = (c.totalBytes + 4095ULL) / 4096ULL;
        if (want > c.totalElems) want = c.totalElems;
        if (want > c.coreCap) want = c.coreCap;
        blocks = static_cast<uint32_t>(want);
    }
    if (!c.affine) {
        return RevinToAclStatus(aclrtlaunch_revin_v9_l1_noaff(
            blocks, c.stream, c.x, c.y, c.mean, c.stdOut, c.B, c.C, c.outNCMode));
    }
    return RevinToAclStatus(aclrtlaunch_revin_v9_l1_aff(
        blocks, c.stream, c.x, c.beta, c.y, c.mean, c.stdOut, c.B, c.C, c.outNCMode));
}

inline bool RevinTryLaunchTinyLow(const RevinDispatchCtx& c, int32_t& rc)
{
    if (!c.affine && c.L == 2u && c.B == 1u && c.C == 1u) {
        rc = RevinToAclStatus(aclrtlaunch_revin_v9_tiny_l2_s1(1u, c.stream, c.x, c.y, c.mean, c.stdOut, c.eps));
        return true;
    }
    if (c.L == 2u && c.B <= 8u && c.C <= 8u) {
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_tiny_l2_aff(1u, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps)
            : aclrtlaunch_revin_v9_tiny_l2_noaff(1u, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps));
        return true;
    }
    if (c.L <= 4u && c.B <= 8u && c.C <= 8u) {
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_tiny_l34_aff(1u, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps)
            : aclrtlaunch_revin_v9_tiny_l34_noaff(1u, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps));
        return true;
    }
    return false;
}

inline bool RevinTryLaunchTinyHigh(const RevinDispatchCtx& c, int32_t& rc)
{
    if (c.C == 2u && c.L == 8u && c.B <= 8u) {
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_tiny_c2l8_aff(1u, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps)
            : aclrtlaunch_revin_v9_tiny_c2l8_noaff(1u, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps));
        return true;
    }
    if (c.C == 2u && (c.L == 16u || c.L == 32u || c.L == 64u) && c.B <= 8u) {
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_tiny_c2p2_aff(1u, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps)
            : aclrtlaunch_revin_v9_tiny_c2p2_noaff(1u, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps));
        return true;
    }
    if (c.L <= 16u && c.B <= 8u && c.C <= 8u) {
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_tiny_dma_aff(1u, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps)
            : aclrtlaunch_revin_v9_tiny_dma_noaff(1u, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps));
        return true;
    }
    return false;
}

inline int32_t RevinLaunchL3C2(const RevinDispatchCtx& c)
{
    const uint32_t nCh = (c.B + 15u) >> 4;
    uint32_t blocks = 1u;
    if (c.totalBytes > 4096ULL) {
        uint32_t want = (nCh + 15u) >> 4;
        if (want > nCh) want = nCh;
        if (want > c.coreCap) want = c.coreCap;
        blocks = want;
    }
    if (blocks > nCh) blocks = nCh;
    if (blocks < 1u) blocks = 1u;
    const uint32_t cPer = nCh / blocks;
    const uint32_t cRem = nCh % blocks;
    const uint64_t partInfo = static_cast<uint64_t>(c.outNCMode & 0x3u) |
                              (static_cast<uint64_t>(cPer & 0x3FFFFFFFu) << 2) |
                              (static_cast<uint64_t>(cRem) << 32);
    if (c.outNCMode != 0u) {
        return RevinToAclStatus(aclrtlaunch_revin_v9_l3c2_nc(
            blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.B, partInfo, c.eps, c.aff));
    }
    if (!c.affine) {
        return RevinToAclStatus(aclrtlaunch_revin_v9_l3c2_noaff(
            blocks, c.stream, c.x, c.y, c.mean, c.stdOut, c.B, partInfo, c.eps));
    }
    return RevinToAclStatus(aclrtlaunch_revin_v9_l3c2_aff(
        blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.B, partInfo, c.eps));
}

inline bool RevinTryLaunchSmall(const RevinDispatchCtx& c, int32_t& rc)
{
    if (c.C == 2u && c.L == 3u) {
        rc = RevinLaunchL3C2(c);
        return true;
    }
    if (c.L <= 16u && c.C <= 64u) {
        uint32_t blocks = 1u;
        if (c.totalBytes > 4096ULL) {
            uint64_t want = (c.totalBytes + 4095ULL) / 4096ULL;
            if (want > c.B) want = c.B;
            if (want > c.coreCap) want = c.coreCap;
            blocks = static_cast<uint32_t>(want);
        }
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_small_l_aff(blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps, c.outNCMode)
            : aclrtlaunch_revin_v9_small_l_noaff(blocks, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps, c.outNCMode));
        return true;
    }
    return false;
}

inline int32_t RevinLaunchC1L512(const RevinDispatchCtx& c)
{
    uint32_t blocks = (c.B < c.coreCap) ? c.B : c.coreCap;
    if (blocks < 1u) blocks = 1u;
    const uint64_t partInfo = static_cast<uint64_t>(c.B / blocks) |
                              (static_cast<uint64_t>(c.B % blocks) << 32);
    if (c.outNCMode != 0u) {
        return RevinToAclStatus(aclrtlaunch_revin_v9_c1_l512_nc(
            blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, partInfo, c.eps, c.aff, c.outNCMode));
    }
    if (!c.affine) {
        return RevinToAclStatus(aclrtlaunch_revin_v9_c1_l512_noaff(
            blocks, c.stream, c.x, c.y, c.mean, c.stdOut, partInfo, c.eps));
    }
    return RevinToAclStatus(aclrtlaunch_revin_v9_c1_l512_aff(
        blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, partInfo, c.eps));
}

inline bool RevinTryLaunchC1(const RevinDispatchCtx& c, int32_t& rc)
{
    if (c.C != 1u) {
        return false;
    }
    const uint64_t xyAlign = (reinterpret_cast<uint64_t>(c.x) | reinterpret_cast<uint64_t>(c.y)) & 31ULL;
    if (c.L == 512u && xyAlign == 0ULL) {
        rc = RevinLaunchC1L512(c);
        return true;
    }
    if (c.L <= 4096u && (c.L & 63u) == 0u) {
        uint32_t blocks = (c.B < c.coreCap) ? c.B : c.coreCap;
        if (blocks < 1u) blocks = 1u;
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_c1_aligned_aff(blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps, c.outNCMode)
            : aclrtlaunch_revin_v9_c1_aligned_noaff(blocks, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps, c.outNCMode));
        return true;
    }
    return false;
}

inline uint32_t RevinPow2CGroup(uint32_t ch)
{
    if (ch == 2u) return 4u;
    if (ch == 4u) return 2u;
    if (ch == 8u) return 1u;
    return 0u;
}

inline bool RevinTryLaunchPow2C(const RevinDispatchCtx& c, int32_t& rc)
{
    const uint64_t lc64 = static_cast<uint64_t>(c.L) * static_cast<uint64_t>(c.C);
    const uint32_t gPow2 = RevinPow2CGroup(c.C);
    if (gPow2 == 0u || (c.L % gPow2) != 0u || (lc64 & 63ULL) != 0ULL || lc64 < 64ULL) {
        return false;
    }
    if (lc64 <= 6144ULL && c.totalBytes > 4096ULL && c.B <= c.coreCap) {
        rc = RevinToAclStatus(c.affine
            ? aclrtlaunch_revin_v9_pow2c_1b_aff(c.B, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, c.blc, c.eps)
            : aclrtlaunch_revin_v9_pow2c_1b_noaff(c.B, c.stream, c.x, c.y, c.mean, c.stdOut, c.blc, c.eps));
        return true;
    }
    if (lc64 <= 12288ULL) {
        uint32_t blocks = 1u;
        if (c.totalBytes > 4096ULL) blocks = (c.B < c.coreCap) ? c.B : c.coreCap;
        rc = RevinToAclStatus(aclrtlaunch_revin_v9_pow2c_multi(
            blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut,
            c.B, c.L, c.C, c.eps, c.aff, c.outNCMode));
        return true;
    }
    return false;
}

inline uint32_t RevinSelectLSplitK(uint32_t B, uint32_t L, uint32_t coreCap)
{
    const uint32_t safeB = (B > 0u) ? B : 1u;
    uint32_t K = coreCap / safeB;
    if (K > 24u) K = 24u;
    while (K > 2u && (L / K) < K * 3u) {
        K >>= 1;
    }
    if ((B & 1u) && (K & 1u) && K > 2u) {
        --K;
    }
    return K;
}

inline int32_t RevinDispatchLSplitC64(const RevinDispatchCtx& c, uint32_t blocks, uint64_t blkInfo)
{
    const bool useMix = (blocks >= 2u && (blocks & 1u) == 0u);
    if (!c.affine) {
        return RevinToAclStatus(useMix
            ? aclrtlaunch_revin_v9_lsplit_c64_noaff_mix(blocks >> 1, c.stream, c.x, c.y, c.mean, c.stdOut, blkInfo, c.eps)
            : aclrtlaunch_revin_v9_lsplit_c64_noaff_vec(blocks, c.stream, c.x, c.y, c.mean, c.stdOut, blkInfo, c.eps));
    }
    return RevinToAclStatus(useMix
        ? aclrtlaunch_revin_v9_lsplit_c64_aff_mix(blocks >> 1, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, blkInfo, c.eps)
        : aclrtlaunch_revin_v9_lsplit_c64_aff_vec(blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut, blkInfo, c.eps));
}

inline bool RevinTryLaunchLSplitC64(const RevinDispatchCtx& c, int32_t& rc)
{
    const uint64_t lc64 = static_cast<uint64_t>(c.L) * static_cast<uint64_t>(c.C);
    const uint64_t ptrAlign = reinterpret_cast<uint64_t>(c.x) | reinterpret_cast<uint64_t>(c.y) |
                              reinterpret_cast<uint64_t>(c.mean) | reinterpret_cast<uint64_t>(c.stdOut);
    if (c.C != 64u || c.L > 4096u || c.B > c.coreCap / 2u || c.coreCap < 2u * c.B ||
        lc64 < 8192ULL || (ptrAlign & 31ULL) != 0ULL) {
        return false;
    }
    const uint32_t K = RevinSelectLSplitK(c.B, c.L, c.coreCap);
    if (K < 2u) {
        return false;
    }
    const uint32_t maxLk = (c.L + K - 1u) / K;
    const uint32_t minLk = c.L / K;
    if (static_cast<uint64_t>(maxLk) * 64ULL > 26624ULL ||
        minLk < K * 3u || static_cast<uint64_t>(K) * 192ULL > lc64) {
        return false;
    }
    const uint32_t mK = (32768u + K - 1u) / K;
    const uint64_t blkInfo = static_cast<uint64_t>(c.L & 0xFFFFu) |
                             (static_cast<uint64_t>(K & 0xFFu) << 16) |
                             (static_cast<uint64_t>(mK & 0xFFFFu) << 24) |
                             (static_cast<uint64_t>((c.L / K) & 0xFFFFu) << 40) |
                             (static_cast<uint64_t>((c.L % K) & 0xFFu) << 56);
    rc = RevinDispatchLSplitC64(c, c.B * K, blkInfo);
    return true;
}

inline int32_t RevinLaunchStream2Pass(const RevinDispatchCtx& c)
{
    const uint32_t cTile = (c.C == 1u) ? 1u : ((c.C >= 64u) ? 64u : c.C);
    const uint32_t totalTasks = c.B * ((c.C + cTile - 1u) / cTile);
    uint32_t blocks = (totalTasks < c.coreCap) ? totalTasks : c.coreCap;
    if (blocks < 1u) blocks = 1u;
    return RevinToAclStatus(aclrtlaunch_revin_v9_stream_2pass(
        blocks, c.stream, c.x, c.gamma, c.beta, c.y, c.mean, c.stdOut,
        c.B, c.L, c.C, c.eps, c.aff, c.outNCMode));
}

}  // namespace

extern "C" int32_t aclnnRevInNorm(
    void* x, void* gamma, void* beta,
    void* y, void* mean, void* stdOut,
    int64_t batch, int64_t seqLen, int64_t channels,
    float eps, bool affine,
    int64_t availableCoreNum, void* stream)
{
    if (!RevinValidatePtrs(x, gamma, beta, y, mean, stdOut, affine, availableCoreNum, stream) ||
        !RevinValidateShape(batch, seqLen, channels, eps)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const RevinDispatchCtx ctx = RevinBuildCtx(
        x, gamma, beta, y, mean, stdOut, batch, seqLen, channels, eps, affine, availableCoreNum, stream);
    if (ctx.L == 1u) {
        return RevinLaunchL1(ctx);
    }
    int32_t rc = ACL_SUCCESS;
    if (RevinTryLaunchTinyLow(ctx, rc) || RevinTryLaunchTinyHigh(ctx, rc) ||
        RevinTryLaunchSmall(ctx, rc) || RevinTryLaunchC1(ctx, rc) ||
        RevinTryLaunchPow2C(ctx, rc) || RevinTryLaunchLSplitC64(ctx, rc)) {
        return rc;
    }
    return RevinLaunchStream2Pass(ctx);
}
