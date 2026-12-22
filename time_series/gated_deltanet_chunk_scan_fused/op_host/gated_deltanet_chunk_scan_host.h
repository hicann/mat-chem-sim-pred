/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GATED_DELTANET_CHUNK_SCAN_HOST_H
#define GATED_DELTANET_CHUNK_SCAN_HOST_H

#include <cstdint>

extern "C" int32_t aclnnGatedDeltanetChunkScan(
    void* q,
    void* k,
    void* v,
    void* alpha,
    void* beta,
    void* initState,
    void* out,
    void* finalState,
    int64_t batch_size,
    int64_t num_heads,
    int64_t seq_len,
    int64_t head_dim,
    void* stream);

#endif  // GATED_DELTANET_CHUNK_SCAN_HOST_H
