<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# spherical_harmonics_ylm（SphericalHarmonicsYlm）

面向 MACE、NequIP、EquiformerV2 等 SO(3) 等变图神经网络的实球谐基算子，不含 Condon-Shortley 相位，满足归一化条件 $\int |Y_{lm}|^2 \mathrm{d}\Omega = 1$。

## 算子接口

| 类型 | 名称 | 必需 | 形状 | dtype | 格式 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 输入 | `direction` | 是 | `[B, N, K, 3]` | `float32` | `ND` | 单位方向向量 |
| 输出 | `ylm` | 是 | `[B, N, K, (lmax + 1)^2]` | `float32` | `ND` | 按 `l` 升序、同 `l` 内 `m = -l..l` 平铺的实球谐分量 |
| 属性 | `lmax` | 否 | 标量 | `int` | — | 最大角动量阶数 `{0, 1, 2, 3, 4}`，默认 `3` |

## 核内实现

- 纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），按 8 方向对齐分块跨核并行（保证输出 32B 对齐，无跨核伪共享）。
- 归一化常数由 `lmax` 动态阶乘比与 `vsqrt` 牛顿精化计算，不写死查表。
- 采用 $(x + \mathrm{i} y)^m = \rho^m(\cos m\varphi + \mathrm{i}\sin m\varphi)$ 代数递推与无 $\rho^m$ 因子约化连带勒让德递推 $Q_l^m(z)$，天然无极点奇点、无近极点 $\sqrt{1 - z^2}$ 相消误差，且无需 `atan2`/`sin`/`cos` 超越函数。

## 构建与验证

```bash
python3 -m pytest tests/ut md/像是气球一样四处撞/spherical_harmonics_ylm/tests -q
MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/spherical_harmonics_ylm --soc=Ascend910B1 --test --ut=auto
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/ylm_opp md/像是气球一样四处撞/spherical_harmonics_ylm
bash scripts/verify_opp_package.sh /tmp/ylm_opp /tmp/ylm_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `71 passed, 1 skipped` | `python3 -m pytest tests/ut md/像是气球一样四处撞/spherical_harmonics_ylm/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/spherical_harmonics_ylm --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_spherical_harmonics_ylm` 通过 |
| OPP 产包 | `passed` | `spherical_harmonics_ylm_custom_opp_ubuntu_aarch64.run`，`sha256=38e81d587af4597e845f7427c3af5540ca8d7c9756d1446e8fd40ce264c10525` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证全部球谐阶数与极点边界用例通过 |
