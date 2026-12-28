/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_SORTED_CSR_TRIPLET_ENUMERATE_OPS_H_
#define MATTERGEN_SORTED_CSR_TRIPLET_ENUMERATE_OPS_H_
#include <torch/extension.h>

#include <tuple>
namespace ascend_kernel
{
std::tuple<at::Tensor, at::Tensor, at::Tensor> sorted_triplets_fused_torch(const at::Tensor& sorted_value,
                                                                           const at::Tensor& rowptr,
                                                                           const at::Tensor& query);
}
#endif  // MATTERGEN_SORTED_CSR_TRIPLET_ENUMERATE_OPS_H_
