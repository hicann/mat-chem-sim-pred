/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_H
#define OPS_H

#include <torch/extension.h>

#include <tuple>

namespace ascend_kernel
{

// mace_scatter_mul_add — MACE conv_tp + scatter_sum 前向融合（direct-invoke，AIV-only）
// 公开契约见 ../README.md；独立正确性基准见 ../tests/golden_torch.py
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_torch(const at::Tensor& node_feats,
                                                                                      const at::Tensor& edge_attrs,
                                                                                      const at::Tensor& tp_weights,
                                                                                      const at::Tensor& edge_index);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_meta(const at::Tensor& node_feats,
                                                                                     const at::Tensor& edge_attrs,
                                                                                     const at::Tensor& tp_weights,
                                                                                     const at::Tensor& edge_index);

// Phase-3（mace_sma_wrapper_slim D3）：带 CSR 三元组直入（必填），跳过 CSR 重建；
// 返回回显（可能物化过的 padded-conformant）CSR。守卫集 = 原入口平权继承 +
// CSR 守卫（int32/形状 (N+1)/(E)/(E)/同设备 + storage padding + is_contiguous）。
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_with_csr_torch(
    const at::Tensor& node_feats, const at::Tensor& edge_attrs, const at::Tensor& tp_weights,
    const at::Tensor& csr_offsets, const at::Tensor& csr_e, const at::Tensor& csr_snd);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_with_csr_meta(
    const at::Tensor& node_feats, const at::Tensor& edge_attrs, const at::Tensor& tp_weights,
    const at::Tensor& csr_offsets, const at::Tensor& csr_e, const at::Tensor& csr_snd);

}  // namespace ascend_kernel

#endif  // OPS_H
