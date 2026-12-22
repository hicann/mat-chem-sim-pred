/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>

#include "acl/acl.h"
#include "ets_holt_winters_damped_scan_host.h"
#include "ets_holt_winters_damped_scan_tiling.h"

namespace {

constexpr uint32_t kMaxBlocks = 64U;
constexpr uint32_t kSeriesTile = 64U;
constexpr int64_t kMaxSeqLen = 2048;
constexpr int64_t kMaxSeries = 65536;
constexpr int64_t kMaxSeason = 32;
constexpr int64_t kMaxHorizon = 192;

bool HasNonNullBuffers(
    const void* seriesY, const void* initLevel, const void* initTrend, const void* initSeason,
    const void* alphaParam, const void* betaParam, const void* gammaParam, const void* phiParam,
    const void* fittedOut, const void* forecastOut, const void* sseOut, const void* stream)
{
    const bool inOk = (seriesY != nullptr) && (initLevel != nullptr) &&
                      (initTrend != nullptr) && (initSeason != nullptr) &&
                      (alphaParam != nullptr) && (betaParam != nullptr) &&
                      (gammaParam != nullptr) && (phiParam != nullptr);
    const bool outOk = (fittedOut != nullptr) && (forecastOut != nullptr) && (sseOut != nullptr);
    return inOk && outOk && (stream != nullptr);
}

bool HasValidParams(int64_t seqLen, int64_t numSeries, int64_t seasonLen, int64_t horizon)
{
    return (seqLen >= 1) && (seqLen <= kMaxSeqLen) &&
           (numSeries >= 1) && (numSeries <= kMaxSeries) &&
           (seasonLen >= 2) && (seasonLen <= kMaxSeason) &&
           (horizon >= 1) && (horizon <= kMaxHorizon);
}

}  // namespace

extern "C" uint32_t aclrtlaunch_ets_holt_winters_damped_scan_kernel(
    uint32_t numBlocks, void* stream,
    void* seriesY, void* initLevel, void* initTrend, void* initSeason,
    void* alphaParam, void* betaParam, void* gammaParam, void* phiParam,
    void* fittedOut, void* forecastOut, void* sseOut,
    EtsHoltWintersDampedScanTiling* tiling);

extern "C" int32_t aclnnEtsHoltWintersDampedScan(
    void* seriesY, void* initLevel, void* initTrend, void* initSeason,
    void* alphaParam, void* betaParam, void* gammaParam, void* phiParam,
    void* fittedOut, void* forecastOut, void* sseOut,
    int64_t seq_len, int64_t num_series, int64_t season_len, int64_t horizon, void* stream)
{
    if (!HasNonNullBuffers(
            seriesY, initLevel, initTrend, initSeason,
            alphaParam, betaParam, gammaParam, phiParam,
            fittedOut, forecastOut, sseOut, stream) ||
        !HasValidParams(seq_len, num_series, season_len, horizon)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    EtsHoltWintersDampedScanTiling tiling{
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(num_series),
        static_cast<uint32_t>(season_len),
        static_cast<uint32_t>(horizon)};

    const uint32_t numTiles =
        (static_cast<uint32_t>(num_series) + kSeriesTile - 1U) / kSeriesTile;
    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, numTiles));
    const uint32_t rc = aclrtlaunch_ets_holt_winters_damped_scan_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        seriesY, initLevel, initTrend, initSeason,
        alphaParam, betaParam, gammaParam, phiParam,
        fittedOut, forecastOut, sseOut, &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}
