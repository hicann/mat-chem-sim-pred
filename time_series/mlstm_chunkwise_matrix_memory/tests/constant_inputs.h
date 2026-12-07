/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "aclnn_mlstm_chunkwise_matrix_memory.h"
#include "../../common/constant_tensor_benchmark.h"

namespace timeseries_examples::mlstm_chunkwise_matrix_memory {

inline float Reference(int64_t attrVal)
{
    constexpr float in0 = 0.15f;
    constexpr float in1 = 0.30f;
    constexpr float in2 = 0.45f;
    constexpr float in3 = 0.60f;
    constexpr float in4 = 0.20f;
    float scale = 1.0f / static_cast<float>(attrVal > 0 ? attrVal : 64);
    float gate = std::exp((in3 - in4) * scale);
    float ref = (in0 * in2) * gate + (in1 * in2) * scale;
    return ref;
}

inline aclnnStatus Prepare(const ConstantTensors& tensors, int64_t attr, uint64_t* bytes, aclOpExecutor** executor)
{
    return aclnnMlstmChunkwiseMatrixMemoryGetWorkspaceSize(tensors.Input(0), tensors.Input(1), tensors.Input(2),
        tensors.Input(3), tensors.Input(4), attr, tensors.Output(), bytes, executor);
}

}  // namespace timeseries_examples::mlstm_chunkwise_matrix_memory
