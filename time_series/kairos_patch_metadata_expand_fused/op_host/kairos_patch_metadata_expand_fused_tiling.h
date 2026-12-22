/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KAIROS_PATCH_METADATA_EXPAND_FUSED_TILING_H
#define KAIROS_PATCH_METADATA_EXPAND_FUSED_TILING_H

#include <cstdint>

/** Host/device tiling POD for Kairos multi-granularity patch metadata expansion. */
struct KairosPatchMetadataExpandFusedTiling {
    uint32_t batch;
    uint32_t input_patches;
    uint32_t output_patches;
};

#endif  // KAIROS_PATCH_METADATA_EXPAND_FUSED_TILING_H
