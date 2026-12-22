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
#include <cmath>
#include <cstdint>

#include "acl/acl.h"
#include "theta_ses_drift_scan_host.h"
#include "theta_ses_drift_scan_tiling.h"

namespace {

constexpr uint32_t kMaxBlocks = 64U;
constexpr uint32_t kChanTile = 64U;
constexpr int64_t kMaxSeqLen = 4096;
constexpr int64_t kMaxChannels = 32768;
constexpr int64_t kMaxHorizon = 256;

bool HasNonNullBuffers(
    const void* ySeq, const void* lInit, const void* alpha, const void* driftSlope,
    const void* fittedOut, const void* forecastOut, const void* mseOut, const void* stream)
{
    const bool inOk = (ySeq != nullptr) && (lInit != nullptr) &&
                      (alpha != nullptr) && (driftSlope != nullptr);
    const bool outOk = (fittedOut != nullptr) && (forecastOut != nullptr) && (mseOut != nullptr);
    return inOk && outOk && (stream != nullptr);
}

bool HasValidParams(
    int64_t seqLen, int64_t channels, int64_t horizon, float phiDamp, float thetaWeight)
{
    const bool dimOk = (seqLen >= 1) && (seqLen <= kMaxSeqLen) &&
                       (channels >= 1) && (channels <= kMaxChannels) &&
                       (horizon >= 1) && (horizon <= kMaxHorizon);
    const bool scalarOk = std::isfinite(phiDamp) && (phiDamp > 0.0f) && (phiDamp <= 1.0f) &&
                          std::isfinite(thetaWeight) && (thetaWeight >= 0.0f) && (thetaWeight <= 2.0f);
    return dimOk && scalarOk;
}

}  // namespace

extern "C" uint32_t aclrtlaunch_theta_ses_drift_scan_kernel(
    uint32_t numBlocks, void* stream,
    void* ySeq, void* lInit, void* alpha, void* driftSlope,
    void* fittedOut, void* forecastOut, void* mseOut,
    ThetaSesDriftScanTiling* tiling);

extern "C" int32_t aclnnThetaSesDriftScan(
    void* ySeq, void* lInit, void* alpha, void* driftSlope,
    void* fittedOut, void* forecastOut, void* mseOut,
    int64_t seq_len, int64_t channels, int64_t horizon,
    float phi_damp, float theta_weight, void* stream)
{
    if (!HasNonNullBuffers(
            ySeq, lInit, alpha, driftSlope, fittedOut, forecastOut, mseOut, stream) ||
        !HasValidParams(seq_len, channels, horizon, phi_damp, theta_weight)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    ThetaSesDriftScanTiling tiling{
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(channels),
        static_cast<uint32_t>(horizon),
        phi_damp,
        theta_weight,
        1.0f / static_cast<float>(seq_len)};

    const uint32_t numTiles =
        (static_cast<uint32_t>(channels) + kChanTile - 1U) / kChanTile;
    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, numTiles));
    const uint32_t rc = aclrtlaunch_theta_ses_drift_scan_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        ySeq, lInit, alpha, driftSlope, fittedOut, forecastOut, mseOut, &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}
