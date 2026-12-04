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

extern "C" uint64_t aclnnCsrHypergraphAttentionTwoStagePropagateFusedGetWorkspaceSize(int64_t nodes, int64_t hyperedges,
                                                                                      int64_t incidences, int64_t heads,
                                                                                      int64_t channels,
                                                                                      int64_t max_edge_size,
                                                                                      int64_t max_node_degree);
extern "C" int32_t aclnnCsrHypergraphAttentionTwoStagePropagateFused(
    void* edge_row_ptr, void* node_index, void* edge_scale, void* node_row_ptr, void* edge_index,
    void* incidence_position, void* node_scale, void* features, void* attention_logits, void* output, int64_t nodes,
    int64_t hyperedges, int64_t incidences, int64_t heads, int64_t channels, int64_t max_edge_size,
    int64_t max_node_degree, int64_t dtype, float negative_slope, void* workspace, uint64_t workspace_size,
    void* stream);
