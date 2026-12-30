/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_EXTRACT_HOST_H
#define BODY_SLICE_EXTRACT_HOST_H

#include <cstdint>

constexpr int32_t kBodySliceModePad = 0;
constexpr int32_t kBodySliceModeCrop = 1;
constexpr int32_t kBodySliceDtypeFloat32 = 0;
constexpr int32_t kBodySliceDtypeFloat16 = 1;

extern "C" uint64_t aclnnBodySliceExtractGetWorkspaceSize(int64_t batch, int64_t d1, int64_t d2, int64_t d3, int64_t s1,
                                                          int64_t s2, int64_t s3);

extern "C" int32_t aclnnBodySliceExtract(void* x, void* starts, void* sizes, void* steps, void* y, int64_t batch,
                                         int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
                                         int32_t mode, float pad_value, int32_t dtype, void* workspace,
                                         uint64_t workspace_size, void* stream);

#endif  // BODY_SLICE_EXTRACT_HOST_H
