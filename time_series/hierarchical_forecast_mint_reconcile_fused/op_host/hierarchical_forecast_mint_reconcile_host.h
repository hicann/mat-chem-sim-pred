/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HIERARCHICAL_FORECAST_MINT_RECONCILE_HOST_H_
#define HIERARCHICAL_FORECAST_MINT_RECONCILE_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnHierarchicalForecastMintReconcile(
    void* yHat, void* wInv, void* sumMat,
    void* yRecOut, void* bBottomOut, void* wlsLossOut,
    int64_t batch_size, int64_t n_total, int64_t m_bottom,
    int64_t pg_iters, float reg_eps, void* stream);

#endif  // HIERARCHICAL_FORECAST_MINT_RECONCILE_HOST_H_
