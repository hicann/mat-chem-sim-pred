/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_FFT3D_BATCH_COMPLEX_OP_HOST_FFT3D_BATCH_COMPLEX_HOST_H
#define PDE_FFT3D_BATCH_COMPLEX_OP_HOST_FFT3D_BATCH_COMPLEX_HOST_H

#include <cstdint>

extern "C" uint64_t aclnnFft3dBatchComplexGetWorkspaceSize(int64_t batch, int64_t nx, int64_t ny, int64_t nz,
                                                           bool inverse, int64_t normMode, int64_t axesMask);

extern "C" int32_t aclnnFft3dBatchComplex(void* x, void* y, int64_t batch, int64_t nx, int64_t ny, int64_t nz,
                                          bool inverse, int64_t normMode, int64_t axesMask, void* workspace,
                                          uint64_t workspaceSize, void* stream);

#endif
