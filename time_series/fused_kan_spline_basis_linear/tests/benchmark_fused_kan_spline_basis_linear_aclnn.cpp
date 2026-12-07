/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "constant_inputs.h"

int main(int argc, char** argv)
{
    using timeseries_examples::ConstantCase;
    using namespace timeseries_examples::fused_kan_spline_basis_linear;
    const std::vector<ConstantCase> cases = {
        {"KAN-Grid8 (32, 512, 64)", 1048576, 8, 0.1065f, 0.2856f},
        {"KAN-Grid16 (16, 1024, 64)", 1048576, 16, 0.1132f, 0.2845f},
        {"KAN-Ultra (8, 2048, 64)", 1048576, 8, 0.1118f, 0.2831f},
        {"KAN-Wide (16, 512, 128)", 1048576, 16, 0.1095f, 0.2827f}
    };
    return timeseries_examples::RunConstantBenchmark(argc, argv, "fused_kan_spline_basis_linear", cases,
        {0.15f, 0.30f, 0.45f}, Prepare, aclnnFusedKanSplineBasisLinear, Reference);
}
