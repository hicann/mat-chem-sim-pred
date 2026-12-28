/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RADIAL_BASIS_BATCH_HOST_H
#define RADIAL_BASIS_BATCH_HOST_H

#include "acl/acl.h"
#include "rbf_common_types.h"

int LaunchRadialBasisBatch(
    void* d, void* idx, void* rbf, int64_t b, int64_t n, int64_t k, int32_t dtype,
    float rc, float rmin, int64_t nb, int64_t p, int64_t availableCoreNum, aclrtStream stream);

#endif  // RADIAL_BASIS_BATCH_HOST_H
