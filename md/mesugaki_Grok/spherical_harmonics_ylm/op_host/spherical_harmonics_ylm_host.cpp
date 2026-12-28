/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_host.h"

#include <cstdint>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_ylm_l0_one(uint32_t blockDim, aclrtStream stream, void* ylm);
uint32_t aclrtlaunch_ylm_l0_tiny(uint32_t blockDim, aclrtStream stream, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_l0_stream(
    uint32_t blockDim, aclrtStream stream, void* ylm, uint32_t rows,
    uint32_t activeBlocks, uint32_t uPer, uint32_t uRem);

uint32_t aclrtlaunch_ylm_one_l1(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm);
uint32_t aclrtlaunch_ylm_one_l2(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm);
uint32_t aclrtlaunch_ylm_one_l3(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm);
uint32_t aclrtlaunch_ylm_one_l4(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm);

uint32_t aclrtlaunch_ylm_utiny_l1(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_utiny_l2(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_utiny_l3(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_utiny_l4(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);

uint32_t aclrtlaunch_ylm_tiny64_l1(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_tiny64_l2(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_tiny64_l3(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_tiny64_l4(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);

uint32_t aclrtlaunch_ylm_small64_l1_c4(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_small64_l2_c4(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_small64_l3_c4(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_small64_l4_c4(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);

uint32_t aclrtlaunch_ylm_small64_l1(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_small64_l2(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_small64_l3(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_small64_l4(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);

uint32_t aclrtlaunch_ylm_med_l1_c2(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_med_l2_c2(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_med_l3_c2(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_med_l4_c2(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);

uint32_t aclrtlaunch_ylm_med_l1(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_med_l2(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_med_l3(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);
uint32_t aclrtlaunch_ylm_med_l4(uint32_t blockDim, aclrtStream stream, void* d, void* y, uint32_t r, uint32_t pk);

uint32_t aclrtlaunch_ylm_stream_l1(
    uint32_t blockDim, aclrtStream stream, void* direction, void* ylm,
    uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem);
uint32_t aclrtlaunch_ylm_stream_l2(
    uint32_t blockDim, aclrtStream stream, void* direction, void* ylm,
    uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem);
uint32_t aclrtlaunch_ylm_stream_l3(
    uint32_t blockDim, aclrtStream stream, void* direction, void* ylm,
    uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem);
uint32_t aclrtlaunch_ylm_stream_l4(
    uint32_t blockDim, aclrtStream stream, void* direction, void* ylm,
    uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem);

uint32_t aclrtlaunch_ylm_safe_l1(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_safe_l2(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_safe_l3(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
uint32_t aclrtlaunch_ylm_safe_l4(uint32_t blockDim, aclrtStream stream, void* direction, void* ylm, uint32_t rows);
}

namespace {

using YlmOneFn = uint32_t (*)(uint32_t, aclrtStream, void*, void*);
using YlmRowsFn = uint32_t (*)(uint32_t, aclrtStream, void*, void*, uint32_t);
using YlmSmallFn = uint32_t (*)(uint32_t, aclrtStream, void*, void*, uint32_t, uint32_t);
using YlmStreamFn = uint32_t (*)(uint32_t, aclrtStream, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t);

constexpr YlmOneFn kOneKernels[4] = {
    aclrtlaunch_ylm_one_l1, aclrtlaunch_ylm_one_l2, aclrtlaunch_ylm_one_l3, aclrtlaunch_ylm_one_l4
};
constexpr YlmRowsFn kSafeKernels[4] = {
    aclrtlaunch_ylm_safe_l1, aclrtlaunch_ylm_safe_l2, aclrtlaunch_ylm_safe_l3, aclrtlaunch_ylm_safe_l4
};
constexpr YlmRowsFn kUtinyKernels[4] = {
    aclrtlaunch_ylm_utiny_l1, aclrtlaunch_ylm_utiny_l2, aclrtlaunch_ylm_utiny_l3, aclrtlaunch_ylm_utiny_l4
};
constexpr YlmRowsFn kTiny64Kernels[4] = {
    aclrtlaunch_ylm_tiny64_l1, aclrtlaunch_ylm_tiny64_l2, aclrtlaunch_ylm_tiny64_l3, aclrtlaunch_ylm_tiny64_l4
};
constexpr YlmSmallFn kSmall64C4Kernels[4] = {
    aclrtlaunch_ylm_small64_l1_c4, aclrtlaunch_ylm_small64_l2_c4,
    aclrtlaunch_ylm_small64_l3_c4, aclrtlaunch_ylm_small64_l4_c4
};
constexpr YlmSmallFn kSmall64Kernels[4] = {
    aclrtlaunch_ylm_small64_l1, aclrtlaunch_ylm_small64_l2,
    aclrtlaunch_ylm_small64_l3, aclrtlaunch_ylm_small64_l4
};
constexpr YlmSmallFn kMedC2Kernels[4] = {
    aclrtlaunch_ylm_med_l1_c2, aclrtlaunch_ylm_med_l2_c2,
    aclrtlaunch_ylm_med_l3_c2, aclrtlaunch_ylm_med_l4_c2
};
constexpr YlmSmallFn kMedKernels[4] = {
    aclrtlaunch_ylm_med_l1, aclrtlaunch_ylm_med_l2, aclrtlaunch_ylm_med_l3, aclrtlaunch_ylm_med_l4
};
constexpr YlmStreamFn kStreamKernels[4] = {
    aclrtlaunch_ylm_stream_l1, aclrtlaunch_ylm_stream_l2,
    aclrtlaunch_ylm_stream_l3, aclrtlaunch_ylm_stream_l4
};

struct YlmLaunchCfg {
    aclrtStream stream;
    void* dir;
    void* out;
    uint32_t rows;
    uint32_t lIdx;
    uint32_t singleWave;
    uint32_t tinyWave;
    uint32_t coreCap;
    uint64_t outBytes;
};

inline uint32_t PackSmallArgs(uint32_t act, uint32_t u)
{
    if (act == 0U) {
        return 0U;
    }
    return (act << 24) | ((u % act) << 16) | (u / act);
}

inline int32_t ToAclStatus(uint32_t rc)
{
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

bool ValidateYlmParams(
    const void* direction, const void* ylm, const void* stream,
    int64_t batchSize, int64_t numAtoms, int64_t numNeighbors,
    int64_t lmax, int64_t availableCoreNum, int64_t& rows64, int64_t& fDim)
{
    if (!direction || !ylm || !stream || availableCoreNum < 1 || lmax < 0 || lmax > 4) {
        return false;
    }
    if (batchSize < 1 || batchSize > 1024 || numAtoms < 1 || numAtoms > 10000 ||
        numNeighbors < 1 || numNeighbors > 128) {
        return false;
    }
    rows64 = batchSize * numAtoms * numNeighbors;
    fDim = (lmax + 1) * (lmax + 1);
    return (rows64 <= (1LL << 22)) && (rows64 * fDim <= (1LL << 25));
}

YlmLaunchCfg BuildYlmLaunchCfg(
    void* direction, void* ylm, void* stream,
    int64_t rows64, int64_t fDim, int64_t lmax, int64_t availableCoreNum)
{
    const uint32_t maxCores = static_cast<uint32_t>(availableCoreNum > 255 ? 255 : availableCoreNum);
    const uint32_t singleWave = (maxCores > 1U) ? (maxCores >> 1) : 1U;
    uint32_t tinyWave = (singleWave < 24U) ? singleWave : 24U;
    if (tinyWave < 1U) {
        tinyWave = 1U;
    }
    const uint64_t outBytes = static_cast<uint64_t>(rows64) * static_cast<uint64_t>(fDim) * 4ULL;
    const uint32_t coreCap = (outBytes >= (48ULL << 20)) ? maxCores : singleWave;
    const uint32_t lIdx = (lmax > 0) ? static_cast<uint32_t>(lmax - 1) : 0U;
    return YlmLaunchCfg{
        reinterpret_cast<aclrtStream>(stream), direction, ylm,
        static_cast<uint32_t>(rows64), lIdx, singleWave, tinyWave, coreCap, outBytes
    };
}

int32_t DispatchL0(const YlmLaunchCfg& cfg)
{
    if (cfg.rows == 1U) {
        return ToAclStatus(aclrtlaunch_ylm_l0_one(cfg.tinyWave, cfg.stream, cfg.out));
    }
    if (cfg.rows <= 8U) {
        return ToAclStatus(aclrtlaunch_ylm_l0_tiny(cfg.tinyWave, cfg.stream, cfg.out, cfg.rows));
    }
    const uint32_t units = (cfg.rows + 127U) >> 7;
    uint32_t active = (units < cfg.coreCap) ? units : cfg.coreCap;
    if (active < 1U) {
        active = 1U;
    }
    const uint32_t launch = (active < cfg.tinyWave) ? cfg.tinyWave : active;
    return ToAclStatus(aclrtlaunch_ylm_l0_stream(
        launch, cfg.stream, cfg.out, cfg.rows, active, units / active, units % active));
}

int32_t DispatchSmall64(const YlmLaunchCfg& cfg, uint32_t units8)
{
    uint32_t active = (units8 + 7U) >> 3;
    if (active > cfg.singleWave) {
        active = cfg.singleWave;
    }
    if (active < 1U) {
        active = 1U;
    }
    const uint32_t pk = PackSmallArgs(active, units8);
    if (active <= 4U && cfg.tinyWave > 4U) {
        return ToAclStatus(kSmall64C4Kernels[cfg.lIdx](cfg.tinyWave, cfg.stream, cfg.dir, cfg.out, cfg.rows, pk));
    }
    return ToAclStatus(kSmall64Kernels[cfg.lIdx](active, cfg.stream, cfg.dir, cfg.out, cfg.rows, pk));
}

int32_t DispatchMed(const YlmLaunchCfg& cfg, uint32_t units8, uint32_t maxUnitsMed)
{
    const uint32_t safeMaxUnits = maxUnitsMed > 0U ? maxUnitsMed : 1U;
    uint32_t active = (units8 + safeMaxUnits - 1U) / safeMaxUnits;
    const uint32_t wantByBytes = static_cast<uint32_t>((cfg.outBytes + 3071ULL) >> 12);
    if (wantByBytes > active) {
        active = wantByBytes;
    }
    if (active > units8) {
        active = units8;
    }
    if (active > cfg.singleWave) {
        active = cfg.singleWave;
    }
    if (active < 1U) {
        active = 1U;
    }
    const uint32_t pk = PackSmallArgs(active, units8);
    if (active <= 2U && cfg.tinyWave > 2U) {
        return ToAclStatus(kMedC2Kernels[cfg.lIdx](cfg.tinyWave, cfg.stream, cfg.dir, cfg.out, cfg.rows, pk));
    }
    return ToAclStatus(kMedKernels[cfg.lIdx](active, cfg.stream, cfg.dir, cfg.out, cfg.rows, pk));
}

int32_t DispatchStream(const YlmLaunchCfg& cfg, uint32_t units8)
{
    uint32_t active = cfg.coreCap;
    const uint32_t minTiles = (cfg.rows + 63U) >> 6;
    if (active > minTiles) {
        active = minTiles;
    }
    if (active < 1U) {
        active = 1U;
    }
    return ToAclStatus(kStreamKernels[cfg.lIdx](
        active, cfg.stream, cfg.dir, cfg.out, cfg.rows, active, units8 / active, units8 % active));
}

int32_t DispatchPositiveLmax(const YlmLaunchCfg& cfg)
{
    const uint64_t ptrMask = reinterpret_cast<uint64_t>(cfg.dir) | reinterpret_cast<uint64_t>(cfg.out);
    if ((ptrMask & 31ULL) != 0ULL) {
        return ToAclStatus(kSafeKernels[cfg.lIdx](1U, cfg.stream, cfg.dir, cfg.out, cfg.rows));
    }
    if (cfg.rows == 1U) {
        return ToAclStatus(kOneKernels[cfg.lIdx](cfg.tinyWave, cfg.stream, cfg.dir, cfg.out));
    }
    if (cfg.rows <= 2U) {
        return ToAclStatus(kUtinyKernels[cfg.lIdx](cfg.tinyWave, cfg.stream, cfg.dir, cfg.out, cfg.rows));
    }
    if (cfg.rows <= 64U) {
        return ToAclStatus(kTiny64Kernels[cfg.lIdx](cfg.tinyWave, cfg.stream, cfg.dir, cfg.out, cfg.rows));
    }
    const uint32_t units8 = (cfg.rows + 7U) >> 3;
    if (cfg.lIdx == 2U && units8 > 32U && units8 <= 64U && cfg.singleWave >= 2U) {
        return ToAclStatus(aclrtlaunch_ylm_med_l3_c2(
            cfg.tinyWave, cfg.stream, cfg.dir, cfg.out, cfg.rows, PackSmallArgs(2U, units8)));
    }
    if (units8 <= cfg.singleWave * 8U) {
        return DispatchSmall64(cfg, units8);
    }
    const uint32_t maxUnitsMed = ((cfg.lIdx == 0U || cfg.lIdx == 2U) ? 256U : 128U) >> 3;
    if (units8 <= cfg.singleWave * maxUnitsMed) {
        return DispatchMed(cfg, units8, maxUnitsMed);
    }
    return DispatchStream(cfg, units8);
}

}  // namespace

extern "C" int32_t aclnnSphericalHarmonicsYlm(
    void* direction, void* ylm,
    int64_t batchSize, int64_t numAtoms, int64_t numNeighbors,
    int64_t lmax, int64_t availableCoreNum, void* stream)
{
    int64_t rows64 = 0;
    int64_t fDim = 0;
    if (!ValidateYlmParams(direction, ylm, stream, batchSize, numAtoms, numNeighbors,
                           lmax, availableCoreNum, rows64, fDim)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const YlmLaunchCfg cfg = BuildYlmLaunchCfg(direction, ylm, stream, rows64, fDim, lmax, availableCoreNum);
    if (lmax == 0) {
        return DispatchL0(cfg);
    }
    return DispatchPositiveLmax(cfg);
}
