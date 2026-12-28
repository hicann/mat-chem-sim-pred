/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_HOST_H
#define QIJI_RN_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "revin_norm_tiling.h"

namespace qiji_rn_host {

aclError RnBuildDispatchTiling(
    int64_t batchSize, int64_t seqLen, int64_t channels,
    float eps, bool affine, int64_t availableCoreNum,
    RnDispatchTiling* tilingOut);

}

extern "C" {

aclError aclnnRevinNormGetWorkspaceSize(
    const void* x, const int64_t* xShape, int64_t xDims,
    const void* gamma, const void* beta,
    float eps, bool affine,
    void* y, void* mean, void* stdOut,
    int64_t availableCoreNum,
    uint64_t* workspaceSize,
    qiji_rn_host::RnDispatchTiling* tilingOut);

aclError aclnnRevinNorm(
    void* workspace, uint64_t workspaceSize,
    const qiji_rn_host::RnDispatchTiling* tiling,
    const void* x, const void* gamma, const void* beta,
    void* y, void* mean, void* stdOut,
    aclrtStream stream);

}

#endif
