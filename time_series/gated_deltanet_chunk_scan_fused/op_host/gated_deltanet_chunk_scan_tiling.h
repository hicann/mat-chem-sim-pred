/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GATED_DELTANET_CHUNK_SCAN_TILING_H
#define GATED_DELTANET_CHUNK_SCAN_TILING_H

#include <cstdint>

/** Host/device tiling POD for Gated DeltaNet matrix-memory recurrence scan. */
struct GatedDeltanetChunkScanTiling {
    uint32_t batch_size;
    uint32_t num_heads;
    uint32_t seq_len;
    uint32_t head_dim;
    uint32_t tile_len;
};

#endif  // GATED_DELTANET_CHUNK_SCAN_TILING_H
