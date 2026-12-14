/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSUM_ALARM_TILING_H
#define CUSUM_ALARM_TILING_H

#include <cstdint>

/** Host/device tiling POD: batch_size, seq_len, reset_on_alarm in {0,1}. */
struct CusumAlarmTiling {
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t reset_on_alarm;
};

#endif  // CUSUM_ALARM_TILING_H
