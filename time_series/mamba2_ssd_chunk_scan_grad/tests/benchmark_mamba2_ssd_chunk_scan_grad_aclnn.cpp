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
    using namespace timeseries_examples::mamba2_ssd_chunk_scan_grad;
    const std::vector<ConstantCase> cases = {
        {"Mamba2-Grad Short (32, 512, 4, 32, 16)", 524288, 64, 0.1483f, 0.2909f},
        {"Mamba2-Grad Long (16, 1024, 8, 64, 16)", 1048576, 64, 0.3650f, 0.4889f},
        {"Mamba2-Grad Ultra (8, 2048, 8, 64, 16)", 1048576, 64, 0.3638f, 0.4831f},
        {"Mamba2-Grad HighHead (16, 512, 16, 64, 32)", 1048576, 64, 0.3589f, 0.4827f}
    };
    return timeseries_examples::RunConstantBenchmark(argc, argv, "mamba2_ssd_chunk_scan_grad", cases,
        {0.15f, 0.30f, 0.45f, 0.60f}, Prepare, aclnnMamba2SsdChunkScanGrad, Reference, false);
}
