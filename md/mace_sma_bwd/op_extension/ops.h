/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_SMA_BWD_OPS_H
#define MACE_SMA_BWD_OPS_H

#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <tuple>

// ASC generates C++-mangled host stubs for these direct-launch kernels. Keep the
// declarations in a header and do not force C linkage; the stream is passed as void*.
void mace_sma_bwd_edge_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* gradOut, uint8_t* nodeFeats,
                              uint8_t* edgeAttrs, uint8_t* tpWeights, uint8_t* gradW, uint8_t* gxe, uint8_t* gradY,
                              uint8_t* offsets, uint8_t* csrE, uint8_t* csrSnd, uint8_t* tiling, uint8_t* invPerm);
void mace_sma_bwd_sender_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* gxe, uint8_t* gradNodeFeats,
                                uint8_t* sndOffsets, uint8_t* sndE, uint8_t* tiling);

namespace ascend_kernel
{

// mace_sma_bwd — MACE 消息链（conv_tp + scatter_sum）融合反传（direct-invoke，AIV-only）
// 公开契约见 ../README.md；op 签名以 register.cpp 的 m.def 为准
std::tuple<at::Tensor, at::Tensor, at::Tensor> mace_sma_bwd_torch(
    const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
    const at::Tensor& tp_weights, const at::Tensor& edge_index, const std::optional<at::Tensor>& csr_offsets,
    const std::optional<at::Tensor>& csr_e, const std::optional<at::Tensor>& csr_snd);

}  // namespace ascend_kernel

#endif  // MACE_SMA_BWD_OPS_H
