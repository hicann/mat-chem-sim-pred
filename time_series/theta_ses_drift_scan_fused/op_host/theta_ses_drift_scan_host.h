/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef THETA_SES_DRIFT_SCAN_HOST_H_
#define THETA_SES_DRIFT_SCAN_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnThetaSesDriftScan(
    void* ySeq, void* lInit, void* alpha, void* driftSlope,
    void* fittedOut, void* forecastOut, void* mseOut,
    int64_t seq_len, int64_t channels, int64_t horizon,
    float phi_damp, float theta_weight, void* stream);

#endif  // THETA_SES_DRIFT_SCAN_HOST_H_
