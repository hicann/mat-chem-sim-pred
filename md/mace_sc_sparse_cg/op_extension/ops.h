/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_SCG_OPS_H
#define MACE_SCG_OPS_H

#include <torch/extension.h>

namespace ascend_kernel
{

// mace_sc_sparse_cg forward（CG 稀疏直算，direct-invoke 三 AIV kernel chunk 流水）
//   x [N,96,16] 自然布局（K3' 尾段行 m = n*96+c → x[m, 0..16) 16 连续）
//   xt [N,16,96] 转置布局（K1 gen_a 消费；集成层 x.transpose(1,2).contiguous()）
//   xtm [16, N*96] v/w 行消费布局（K2'/K3'；集成层 x.permute(2,0,1).contiguous()）
//   z1 [N,23,96] / z2 [N,4,96] / z3 [N,96]（集成层 3×mm 预计算直出）
//   u1 [16]（常量包）
//   nnz 表（j 主序、pad8；golden builder tests/golden_torch.py::build_sparse_cg_tables）:
//     tabf_j [P'] i32 合并行号 j（u3p j=i*23+k ∈[0,368) ∪ u2p 行 368+k'）
//     tabf_v [P'] i32 / tabf_w [P'] i32 / tabf_val [P'] f32
//   → out [N,96]
//   chunk 粒度 host 固定 512 节点（DESIGN §5.0 Mc=49152；不接 CANNBOT_SC_MCNODES——
//   F4 勘误：与 tile_merge 的 runtime 粒度互斥关系见 TRIAGE/DESIGN）
at::Tensor mace_sc_sparse_cg_torch(const at::Tensor& x, const at::Tensor& xt, const at::Tensor& xtm,
                                   const at::Tensor& z1, const at::Tensor& z2, const at::Tensor& z3,
                                   const at::Tensor& u1, const at::Tensor& tabf_j, const at::Tensor& tabf_v,
                                   const at::Tensor& tabf_w, const at::Tensor& tabf_val);

}  // namespace ascend_kernel

#endif  // MACE_SCG_OPS_H
