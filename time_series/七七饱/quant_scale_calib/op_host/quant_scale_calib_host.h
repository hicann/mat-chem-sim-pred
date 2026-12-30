/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_QUANT_SCALE_CALIB_HOST_H
#define TIME_SERIES_QUANT_SCALE_CALIB_HOST_H

#include <cstdint>

#include "acl/acl.h"

aclError aclnnQuantScaleCalib(const void* x, int64_t rows, int64_t cols, int64_t mode, int64_t qmin, int64_t qmax,
                              float percentile, void* scale, void* zp, void* q, aclrtStream stream);

#endif  // TIME_SERIES_QUANT_SCALE_CALIB_HOST_H
