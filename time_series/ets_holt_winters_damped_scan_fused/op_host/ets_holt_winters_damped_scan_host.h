/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ETS_HOLT_WINTERS_DAMPED_SCAN_HOST_H
#define ETS_HOLT_WINTERS_DAMPED_SCAN_HOST_H

#include <cstdint>

extern "C" int32_t aclnnEtsHoltWintersDampedScan(
    void* seriesY,
    void* initLevel,
    void* initTrend,
    void* initSeason,
    void* alphaParam,
    void* betaParam,
    void* gammaParam,
    void* phiParam,
    void* fittedOut,
    void* forecastOut,
    void* sseOut,
    int64_t seq_len,
    int64_t num_series,
    int64_t season_len,
    int64_t horizon,
    void* stream);

#endif  // ETS_HOLT_WINTERS_DAMPED_SCAN_HOST_H
