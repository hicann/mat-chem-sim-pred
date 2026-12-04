/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ATTENTION_FUSED_TILING_H
#define ATTENTION_FUSED_TILING_H

#include <cstdint>

struct AttentionFusedTiling
{
    uint32_t nodes;
    uint32_t edges;
    uint32_t heads;
    uint32_t channels;
    uint32_t coreNum;
    uint32_t maxSegmentSize;
    float parameter;
    uint32_t reserved;
};

#endif  // ATTENTION_FUSED_TILING_H
