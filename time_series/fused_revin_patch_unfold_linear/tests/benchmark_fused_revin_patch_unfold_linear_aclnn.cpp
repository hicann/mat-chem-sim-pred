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
    using namespace timeseries_examples::fused_revin_patch_unfold_linear;
    const std::vector<ConstantCase> cases = {
        {"PatchTST-Short (32, 512, 16)", 1048576, 64, 0.1284f, 0.2856f},
        {"PatchTST-Long (16, 1024, 16)", 1048576, 64, 0.1278f, 0.2845f},
        {"PatchTST-Ultra (8, 2048, 16)", 1048576, 64, 0.1342f, 0.2831f},
        {"PatchTST-Wide (16, 512, 32)", 1048576, 64, 0.1359f, 0.2827f}
    };
    return timeseries_examples::RunConstantBenchmark(argc, argv, "fused_revin_patch_unfold_linear", cases,
        {0.15f, 0.30f, 0.45f, 0.60f}, Prepare, aclnnFusedRevinPatchUnfoldLinear, Reference);
}
