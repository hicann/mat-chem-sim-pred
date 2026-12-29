<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# cg_tensor_product（CgTensorProduct）

面向 MACE、NequIP、EquiformerV2 等 SO(3) 等变图神经网络的多路径 Clebsch-Gordan 张量积融合缩并算子。

## 算子接口

| 类型 | 名称 | 必需 | 形状 | dtype | 格式 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 输入 | `a` | 是 | `[..., 2l_1 + 1]` | `float32` | `ND` | 左特征输入（支持 2D/3D 等批量前置维） |
| 输入 | `b` | 是 | `[..., 2l_2 + 1]` | `float32` | `ND` | 右特征输入 |
| 输入 | `w` | 是 | `[P, 2L_o + 1, 2l_1 + 1, 2l_2 + 1]` | `float32` | `ND` | 已吸收 CG 系数的路径权重 |
| 输入 | `path` | 是 | `[P, 4]` | `int32` | `ND` | 路径表 `(l_out, offset_a, offset_b, offset_out)` |
| 输出 | `out` | 是 | `[..., sum(2l_out + 1)]` | `float32` | `ND` | 同 `l_out` 累加结果；`P = 0` 时输出最后一维为 `0` |
| 属性 | `l_1`、`l_2` | 否 | 标量 | `int` | — | 输入角量子数 `[0, 3]`，默认 `1` |

## 核内实现

- 纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），按 8 样本对齐分块多核并行。
- 当路径表满足 `offset_a == 0 && offset_b == 0` 时，核内按路径升序将 `W[0..P)` 一次性折叠为片上 UB 常驻等效权重 `wEff[outWidth, d1 * d2]`（上限仅 `4.9 KiB`），每条路径权重严格仅加载一次，随后对每个样本一次计算外积完成全路径缩并；同时保留支持非零输入偏移的通用回退路径。

## 构建与验证

```bash
python3 -m pytest tests/ut md/像是气球一样四处撞/cg_tensor_product/tests -q
MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/cg_tensor_product --soc=Ascend910B1 --test --ut=auto
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/cg_opp md/像是气球一样四处撞/cg_tensor_product
bash scripts/verify_opp_package.sh /tmp/cg_opp /tmp/cg_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `71 passed, 1 skipped` | `python3 -m pytest tests/ut md/像是气球一样四处撞/cg_tensor_product/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/cg_tensor_product --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_cg_tensor_product` 通过 |
| OPP 产包 | `passed` | `cg_tensor_product_custom_opp_ubuntu_aarch64.run`，`sha256=8479c86e8bb14fefe1d71a0cf7234e10c77e02af68074ca23c2c1f1848eca39a` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证零偏移折叠与非零偏移回退等全部用例通过 |
