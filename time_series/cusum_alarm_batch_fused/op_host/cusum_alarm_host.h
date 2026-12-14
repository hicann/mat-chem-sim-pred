/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSUM_ALARM_HOST_H
#define CUSUM_ALARM_HOST_H

#include <cstdint>

/**
 * Experimental host launch shim for batched two-sided CUSUM alarm.
 * Validates pointer presence, positive B/T within int32, and reset flag in {0,1}.
 * Does not verify device allocation size, dtype, or layout.
 */
extern "C" int32_t aclnnCusumAlarm(
    void* x, void* mu, void* driftK, void* thresholdH,
    void* sPos, void* sNeg, void* alarms,
    int64_t batch_size, int64_t seq_len, int32_t reset_on_alarm,
    void* stream);

#endif  // CUSUM_ALARM_HOST_H
