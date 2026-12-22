/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_SC_BWD_OPS_H
#define MACE_SC_BWD_OPS_H

#include <torch/extension.h>

namespace ascend_kernel
{

// mace_sc_bwd（SymmetricContraction 稀疏直算融合反传，Phase-2，纯 AIV m-major 双 kernel）
// 契约（DESIGN §3，签名以 register.cpp 的 m.def 为准）:
//   输入: grad_out [N,96] f32 / x [N,96,16] / z1 [N,23,96] / z2 [N,4,96] / z3 [N,96] /
//         u1 [16]（全 f32，自然布局——输入转置在本 extension 内完成，WALKTHROUGH F10）
//         nnz 表（golden builder k 主序，pad8）: tab_j [P] i32（j=i*23+k）、
//         tab_p [P] i32（p=w*16+v）、tab_v [P] f32、tab2_k [P2] i32、
//         tab2_p [P2] i32、tab2_v [P2] f32
//   输出: gxt [16, N*96]（(v, m) 行主序，m = n*96+c）——集成层一次
//         view(16,N,96).permute(1,2,0).contiguous() 回 grad_x [N,96,16]
at::Tensor mace_sc_bwd_torch(const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& z1,
                             const at::Tensor& z2, const at::Tensor& z3, const at::Tensor& u1, const at::Tensor& tab_j,
                             const at::Tensor& tab_p, const at::Tensor& tab_v, const at::Tensor& tab2_k,
                             const at::Tensor& tab2_p, const at::Tensor& tab2_v);

}  // namespace ascend_kernel

#endif  // MACE_SC_BWD_OPS_H
