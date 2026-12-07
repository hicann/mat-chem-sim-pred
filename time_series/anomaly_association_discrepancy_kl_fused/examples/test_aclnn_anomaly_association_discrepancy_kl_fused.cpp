/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../tests/constant_inputs.h"

int main(int argc, char** argv)
{
    using namespace timeseries_examples::anomaly_association_discrepancy_kl_fused;
    constexpr int64_t attribute = 64;
    return timeseries_examples::RunConstantSmoke(argc, argv, {0.15f, 0.30f, 0.45f}, attribute,
        Reference(attribute), "aclnnAnomalyAssociationDiscrepancyKlFused", Prepare, aclnnAnomalyAssociationDiscrepancyKlFused);
}
