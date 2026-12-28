/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_HOST_H
#define QIJI_SW_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "sliding_window_gather_tiling.h"

namespace qiji_sw_host {

struct SwTensorView {
    void* data;
    int64_t dim0;
    int64_t dim1;
    int64_t dim2;
    int32_t numDims;
    int32_t dtype;
};

struct SwOpExecutor {
    SwDispatchTiling tiling;
    void* xData;
    void* outData;
    void* indexData;
};

aclError SwPlanDispatch(
    int64_t lenN, int64_t dimC, int64_t win, int64_t stride, int64_t dilation,
    int32_t dtype, int64_t aivCoreNum, bool xAl, bool yAl, bool iAl,
    SwDispatchTiling* outTiling);

void SwDestroyExecutor(SwOpExecutor* executor);

}

aclError aclnnSlidingWindowGatherGetWorkspaceSize(
    const qiji_sw_host::SwTensorView* x,
    int64_t win,
    int64_t stride,
    int64_t dilation,
    const qiji_sw_host::SwTensorView* out,
    const qiji_sw_host::SwTensorView* index,
    uint64_t* workspaceSize,
    qiji_sw_host::SwOpExecutor** executor);

aclError aclnnSlidingWindowGather(
    void* workspace,
    uint64_t workspaceSize,
    qiji_sw_host::SwOpExecutor* executor,
    aclrtStream stream);

#endif
