/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../spectral_basis_plan.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(CsrChebyshevBasisK3FusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, edges);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CsrChebyshevBasisK3Fused, CsrChebyshevBasisK3FusedTilingData)
}  // namespace optiling

namespace
{
using Plan = GraphOpp::SpectralBasisPlan<optiling::CsrChebyshevBasisK3FusedTilingData, 3>;
using GraphAdapter = GraphOpp::Adapter<Plan, 4, 2>;
}  // namespace

#define GRAPH_OPP
#include "csr_chebyshev_basis_k3_fused_def.h"
