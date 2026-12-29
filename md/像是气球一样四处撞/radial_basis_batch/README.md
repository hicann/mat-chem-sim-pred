<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# radial_basis_batch（RadialBasisBatch）

面向 MACE、NequIP 等机器学习势函数（ML-MD）的批量径向贝塞尔基与平滑多项式截断包络融合算子。

## 算子接口

| 类型 | 名称 | 必需 | 形状 | dtype | 格式 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 输入 | `d` | 是 | `[B, N, K]` | `float32` / `float16` | `ND` | 邻居距离 |
| 输入 | `idx` | 是 | `[B, N, K]` | `int32` | `ND` | 邻居索引，`-1` 表示空槽 |
| 输出 | `rbf` | 是 | `[B, N, K, N_b]` | 同 `d` | `ND` | 贝塞尔径向基与多项式截断包络之积 |
| 属性 | `r_c` | 否 | 标量 | `float` | — | 截断半径 `[3.0, 8.0]`，默认 `5.0` |
| 属性 | `r_min` | 否 | 标量 | `float` | — | 距离下界 `[0.5, 2.0]`（满足 `r_c - r_min >= 1.0`），默认 `0.5` |
| 属性 | `n_b` | 否 | 标量 | `int` | — | 基函数通道数 `[1, 16]`，默认 `8` |
| 属性 | `p` | 否 | 标量 | `int` | — | 包络阶数 `{4, 5}`，默认 `5` |

## 核内实现

- 纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），按 32 边对齐分块跨核并行（保证 FP32/FP16 与任意 `N_b` 下均 32B/64B 对齐，无跨核伪共享）。
- 对 `idx == -1` 或 `r >= r_c` 的边立即短路写 `0`，跳过三角与幂次计算；对 `r <= r_min` 钳位至解析极限 `sqrt(2 / span) * n * pi / span * env`；对 `r > r_min` 采用无相消 `sin(n * pi * x)` 精确 Cody-Waite 约简与度-11 多项式求值；`float16` 路径内部在 `float32` 计算再舍入回 `float16`。

## 构建与验证

```bash
python3 -m pytest tests/ut md/像是气球一样四处撞/radial_basis_batch/tests -q
MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/radial_basis_batch --soc=Ascend910B1 --test --ut=auto
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/rbb_opp md/像是气球一样四处撞/radial_basis_batch
bash scripts/verify_opp_package.sh /tmp/rbb_opp /tmp/rbb_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `73 passed, 1 skipped` | `python3 -m pytest tests/ut md/像是气球一样四处撞/radial_basis_batch/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/radial_basis_batch --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_radial_basis_batch` 通过 |
| OPP 产包 | `passed` | `radial_basis_batch_custom_opp_ubuntu_aarch64.run`，`sha256=2ad4178425a6c795de6ad3f726537e05694c2b4b6e824aa8d28c019453e7f88f` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证全部 FP32/FP16 与边界用例通过 |
