/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_BUCKET_PACK_MASK_HOST_H
#define TIME_SERIES_BUCKET_PACK_MASK_HOST_H

#include <cstdint>

#include "acl/acl.h"

aclError aclnnBucketPackMask(const void* seqs, const void* offsets, const void* boundaries, int64_t batch, int64_t rows,
                             int64_t channels, int64_t groups, int64_t cap, int64_t buckets, bool isHalf,
                             float padValue, void* packed, void* mask, void* inverse, void* caps, aclrtStream stream);

#endif  // TIME_SERIES_BUCKET_PACK_MASK_HOST_H
