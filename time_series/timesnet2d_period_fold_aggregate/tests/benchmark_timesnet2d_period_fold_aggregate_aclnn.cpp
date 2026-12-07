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
    using namespace timeseries_examples::timesnet2d_period_fold_aggregate;
    const std::vector<ConstantCase> cases = {
        {"TimesNet-Short (32, 512, 64)", 1048576, 16, 0.1264f, 0.2836f},
        {"TimesNet-Long (16, 1024, 64)", 1048576, 16, 0.1238f, 0.2845f},
        {"TimesNet-Ultra (8, 2048, 64)", 1048576, 16, 0.1302f, 0.2824f},
        {"TimesNet-Wide (16, 512, 128)", 1048576, 16, 0.1299f, 0.2795f}
    };
    return timeseries_examples::RunConstantBenchmark(argc, argv, "timesnet2d_period_fold_aggregate", cases,
        {0.15f, 0.30f, 0.45f}, Prepare, aclnnTimesnet2dPeriodFoldAggregate, Reference);
}
