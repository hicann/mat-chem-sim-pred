/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SGEMM_FP16_CUBE_HOST_H
#define SGEMM_FP16_CUBE_HOST_H

#include <cstdint>

extern "C" uint64_t aclnnSgemmFp16CubeGetWorkspaceSize(
    int64_t batch, int64_t m, int64_t n, int64_t k, bool transpose_a, bool transpose_b);

extern "C" int32_t aclnnSgemmFp16Cube(
    void* a, void* b, void* c,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t s_a, int64_t s_b, bool transpose_a, bool transpose_b,
    void* workspace, uint64_t workspace_size, void* stream);

#endif
