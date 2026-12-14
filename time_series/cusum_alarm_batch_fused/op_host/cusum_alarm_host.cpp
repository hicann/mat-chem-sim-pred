/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Experimental host launch shim for batched two-sided CUSUM alarm.
 * Validates pointer presence, positive B/T within int32, and reset flag in {0,1}
 * before kernel launch. Does not verify device allocation size, dtype, or layout.
 */
#include <algorithm>
#include <cstdint>
#include <limits>
#include "acl/acl.h"
#include "cusum_alarm_host.h"
#include "cusum_alarm_tiling.h"

namespace {
constexpr uint32_t kMaxBlocks = 40U;
}  // namespace

extern "C" uint32_t aclrtlaunch_cusum_alarm_kernel(
    uint32_t numBlocks, void* stream,
    void* x, void* mu, void* driftK, void* thresholdH,
    void* sPos, void* sNeg, void* alarms,
    CusumAlarmTiling* tiling);

extern "C" int32_t aclnnCusumAlarm(
    void* x, void* mu, void* driftK, void* thresholdH,
    void* sPos, void* sNeg, void* alarms,
    int64_t batch_size, int64_t seq_len, int32_t reset_on_alarm,
    void* stream)
{
    if (!x || !mu || !driftK || !thresholdH || !sPos || !sNeg || !alarms || !stream ||
        batch_size <= 0 || seq_len <= 0 ||
        batch_size > std::numeric_limits<int32_t>::max() ||
        seq_len > std::numeric_limits<int32_t>::max() ||
        (reset_on_alarm != 0 && reset_on_alarm != 1)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    CusumAlarmTiling tiling{
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(reset_on_alarm)};

    const uint32_t blockDim =
        std::min(kMaxBlocks, std::max(1U, static_cast<uint32_t>(batch_size)));
    const uint32_t result = aclrtlaunch_cusum_alarm_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        x, mu, driftK, thresholdH, sPos, sNeg, alarms, &tiling);

    return result == 0U ? ACL_SUCCESS : static_cast<int32_t>(result);
}
