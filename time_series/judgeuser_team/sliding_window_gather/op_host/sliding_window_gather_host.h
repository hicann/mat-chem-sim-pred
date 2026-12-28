/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SLIDING_WINDOW_GATHER_HOST_H
#define SLIDING_WINDOW_GATHER_HOST_H

#include "acl/acl.h"
#include "swg_common_types.h"

extern "C" void run_kernel(
    GM_ADDR x,
    const TensorGroupInfo& info_x,
    GM_ADDR out,
    const TensorGroupInfo& info_out,
    GM_ADDR index,
    const TensorGroupInfo& info_index,
    int64_t availableCoreNum,
    aclrtStream stream,
    int64_t win,
    int64_t stride,
    int64_t dilation);

int LaunchSlidingWindowGather(
    void* x, int64_t n, int64_t c, void* out, void* index,
    int64_t win, int64_t stride, int64_t dilation,
    int64_t availableCoreNum, aclrtStream stream);

#endif  // SLIDING_WINDOW_GATHER_HOST_H
