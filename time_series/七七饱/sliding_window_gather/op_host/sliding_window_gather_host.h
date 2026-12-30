/**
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

#include <cstdint>

extern "C" uint64_t aclnnSlidingWindowGatherGetWorkspaceSize(int64_t length, int64_t channels, int64_t win,
                                                             int64_t stride, int64_t dilation);

extern "C" int32_t aclnnSlidingWindowGather(void* x, void* out, void* index, int64_t length, int64_t channels,
                                            int64_t win, int64_t stride, int64_t dilation, void* workspace,
                                            uint64_t workspace_size, void* stream);

#endif  // SLIDING_WINDOW_GATHER_HOST_H
