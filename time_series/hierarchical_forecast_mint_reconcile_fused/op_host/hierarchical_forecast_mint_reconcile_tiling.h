/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HIERARCHICAL_FORECAST_MINT_RECONCILE_TILING_H_
#define HIERARCHICAL_FORECAST_MINT_RECONCILE_TILING_H_

#include <cstdint>

struct HierarchicalForecastMintReconcileTiling {
    uint32_t batch_size;
    uint32_t n_total;
    uint32_t m_bottom;
    uint32_t pg_iters;
    float reg_eps;
};

#endif  // HIERARCHICAL_FORECAST_MINT_RECONCILE_TILING_H_
