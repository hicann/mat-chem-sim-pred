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
    using namespace timeseries_examples::anomaly_association_discrepancy_kl_fused;
    const std::vector<ConstantCase> cases = {
        {"Anomaly-SWaT (32, 8, 256, 32)", 2097152, 64, 0.1343f, 0.2767f},
        {"Anomaly-WADI (16, 8, 512, 32)", 2097152, 64, 0.1449f, 0.2895f},
        {"Anomaly-SMD (8, 8, 1024, 32)", 2097152, 64, 0.1439f, 0.2898f},
        {"Anomaly-PSM (16, 16, 512, 32)", 4194304, 64, 0.1554f, 0.2889f}
    };
    return timeseries_examples::RunConstantBenchmark(argc, argv, "anomaly_association_discrepancy_kl_fused", cases,
        {0.15f * 1.0f, 0.15f * 2.0f, 0.15f * 3.0f}, Prepare, aclnnAnomalyAssociationDiscrepancyKlFused, [](int64_t attribute) { return Reference(attribute, 0.15f * 3.0f); });
}
