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

extern "C" uint64_t aclnnBodySliceExtractGetWorkspaceSize(
    int64_t batch, int64_t inD0, int64_t inD1, int64_t inD2,
    int64_t outS0, int64_t outS1, int64_t outS2);

extern "C" int32_t aclnnBodySliceExtract(
    void* x, void* starts, void* sizes, void* steps, void* y,
    int64_t batch, int64_t inD0, int64_t inD1, int64_t inD2,
    int64_t outS0, int64_t outS1, int64_t outS2,
    int32_t dtypeCode, const char* mode, float padValue,
    void* workspace, uint64_t workspaceSize, void* stream);

#endif
