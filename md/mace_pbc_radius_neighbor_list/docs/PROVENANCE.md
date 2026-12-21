<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# PBC Radius Neighbor List 来源与第三方说明

## 贡献前实现

本公开算子的 PBC device 实现来自贡献前源仓：

- 仓库：<https://gitcode.com/guanwenting/mace-off.git>
- 提交：`406eaa7f50420168794dbb52fa025594a0669afe`
- 历史路径：`operators/neighbor_list/op_kernel/mace_pbc_radius_neighbor_list_kernel.asc`
- 原始文件 SHA-256：`cfb17aaee6386b98332737ac5d7b5f0f931f7ee2429403530704a735534da3c3`

当前共享实现 `md/common/mace_pbc_radius_neighbor_list_impl.inc` 在该基础上拆分公开 mask/emit/expand 阶段，保留周期边判定、边发射和 shift 展开语义，并加入 64 位 workspace 对齐、边界校验和公开 ACLNN 组合。当前聚合文件及实现片段的 SHA-256 为：

```text
641a5561f54cd683d117ab7ebafc8941a4d4e76eb51d2069926a342f5e0f47cb  md/common/mace_pbc_radius_neighbor_list_impl.inc
70e8f30bc9e546d4c57f55bc2267b2eedc191d27c52b9ac0095bc43bc8ad18cd  md/common/mace_pbc_radius_neighbor_list_impl_common.inc
d2fba06491853cdce0b7233886975a6bedb800b4e86c40dc6ecc81726f77cad5  md/common/mace_pbc_radius_neighbor_list_mask_impl.inc
76a850ee2fb53a5d784fc268768399829ee5db044291dbabc3b47a61e85f2f73  md/common/mace_pbc_radius_neighbor_list_emit_impl.inc
e97108544b5e233d9f81e3226aaa34de8ee4259261135cf0ccc85c2e516f1b91  md/common/mace_pbc_radius_neighbor_list_expand_impl.inc
```

## OpDef 注册包装器

`op_host/mace_pbc_radius_nl_mask_def.cpp` 是本次公开多阶段重构新增的 mask 专用 OpDef 注册包装器，仅声明输入、输出、属性、推断函数和 tiling 注册关系，不包含 mask 算法。该文件由贡献者按本仓库 OpDef 形式编写，并非从第三方 OpDef 文件复制。其数学实现和 PBC 语义仍来自上一节所列贡献前源仓。

该文件保留 CANN OSL v2 头，并在文件中直接注明此来源。第三方 OpDef 模板中的通用注册宏和 API 调用仅作为接口使用，不视为复制第三方算法实现。

## 外部语义参考

以下项目仅作为算法语义和独立正确性对照，不因参考而被声明为本项目原创实现：

- NVIDIA `nvalchemi-toolkit-ops`：<https://github.com/NVIDIA/nvalchemi-toolkit-ops>，Apache-2.0，许可证见 <https://github.com/NVIDIA/nvalchemi-toolkit-ops/blob/main/LICENSE>。用于 PBC、prewrapped 坐标和 unit shift 的语义对照。
- `matscipy`：<https://github.com/libAtoms/matscipy>，LGPL-2.1，许可证见 <https://github.com/libAtoms/matscipy/blob/master/LICENSE>。`tests/golden_torch.py` 中保留了可选外部交叉验证入口；该依赖不是运行公开算子或默认 reference 测试的必要条件。

本 PR 不分发上述第三方项目的源码、wheel、虚拟环境或许可证文本副本。历史 `reference/nvalchemiops_neighbors/`、`reference/ops_gnn_*`、matscipy 环境和研发脚本均未进入交付树。外部交叉验证应使用调用方自行授权的依赖环境；默认正确性验证使用仓内独立 `tests/golden_torch.py` 和公开 ACLNN smoke 中的 CPU/double 参考。
