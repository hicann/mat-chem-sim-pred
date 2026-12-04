/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <cstdint>

extern "C" uint64_t aclnnCsrGatv2DynamicAttentionAggregateFusedGetWorkspaceSize(int64_t nodes, int64_t edges,
                                                                                int64_t heads, int64_t channels,
                                                                                int64_t max_segment_size);
extern "C" int32_t aclnnCsrGatv2DynamicAttentionAggregateFused(void* row_ptr, void* source_index,
                                                               void* source_projected, void* target_projected,
                                                               void* attention, void* output, int64_t nodes,
                                                               int64_t edges, int64_t heads, int64_t channels,
                                                               int64_t max_segment_size, float negative_slope,
                                                               void* workspace, uint64_t workspace_size, void* stream);
