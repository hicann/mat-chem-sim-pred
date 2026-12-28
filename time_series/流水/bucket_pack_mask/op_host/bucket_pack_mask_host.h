/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BUCKET_PACK_MASK_HOST_H_
#define BUCKET_PACK_MASK_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnBucketPackMaskDirect(
    void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps,
    int64_t nrows, int64_t ncols, int64_t batch, int64_t ng, int64_t cap, bool isF16,
    const int64_t* boundaries, int64_t bLen, float padValue, void* stream);

#endif  // BUCKET_PACK_MASK_HOST_H_
