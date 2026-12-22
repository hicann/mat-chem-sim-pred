/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOIRAI2_PARTIAL_ROTARY_QK_FUSED_HOST_H
#define MOIRAI2_PARTIAL_ROTARY_QK_FUSED_HOST_H

#include <cstdint>

extern "C" int32_t aclnnMoirai2PartialRotaryQkFused(
    void* query, void* key, void* cosine, void* sine, void* sequence_id,
    void* query_output, void* key_output,
    int64_t batch, int64_t heads, int64_t sequence_length,
    int64_t head_dim, int64_t rotary_dim, int64_t table_length,
    void* workspace, uint64_t workspace_size, void* stream);

#endif  // MOIRAI2_PARTIAL_ROTARY_QK_FUSED_HOST_H
