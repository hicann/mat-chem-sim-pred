/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GAUSSIAN_MIXTURE_CRPS_GRAD_HOST_H_
#define GAUSSIAN_MIXTURE_CRPS_GRAD_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnGaussianMixtureCrpsGrad(
    void* yTarget, void* weights, void* means, void* stds,
    void* crpsOut, void* gradWeightOut, void* gradMeanOut, void* gradStdOut,
    int64_t batch_size, int64_t num_comp, float min_std, void* stream);

#endif  // GAUSSIAN_MIXTURE_CRPS_GRAD_HOST_H_
