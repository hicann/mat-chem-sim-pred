/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("hierarchical_forecast_mint_reconcile_kernel_impl.h")
#include "hierarchical_forecast_mint_reconcile_kernel_impl.h"
#else
#include "../../op_kernel/hierarchical_forecast_mint_reconcile_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void hierarchical_forecast_mint_reconcile_fused(
    GM_ADDR yHat, GM_ADDR wInv, GM_ADDR sumMat,
    GM_ADDR yRecOut, GM_ADDR bBottomOut, GM_ADDR wlsLossOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const HierarchicalForecastMintReconcileTiling params{data.batch_size, data.n_total, data.m_bottom,
        data.pg_iters, data.reg_eps};
    HierarchicalForecastMintReconcileKernel kernel;
    kernel.Init(yHat, wInv, sumMat, yRecOut, bBottomOut, wlsLossOut, params);
    kernel.Process();
}
