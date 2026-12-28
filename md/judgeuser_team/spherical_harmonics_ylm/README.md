<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# spherical_harmonics_ylm

## 1. 功能与工业应用场景

`SphericalHarmonicsYlm` 面向 MACE、NequIP、EquiformerV2 等 SO(3) 等变图神经网络势函数与分子性质预测，将方向向量 `direction[B, N, K, 3]` 展开为不含 Condon-Shortley 相位的实球谐基 `ylm[B, N, K, (lmax+1)^2]`（支持 `lmax ∈ {0, 1, 2, 3, 4}`）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `direction` | `[B, N, K, 3]` | `float32` | `ND` | 方向向量 |
| Attr | `lmax` | scalar | `int64` | — | `{0, 1, 2, 3, 4}`，默认 `3` |
| Output | `ylm` | `[B, N, K, (lmax+1)^2]` | `float32` | `ND` | 按 `l=0..lmax`、`m=-l..l` 平铺 |

精度与不变式：满足 $\sum_m |Y_{lm}|^2 = (2l+1)/(4\pi)$，相对误差 `< 1e-5`（`lmax=0..4`）。支持芯片：`Ascend910B`。

## 3. 验证命令

```bash
op=md/judgeuser_team/spherical_harmonics_ylm
soc=Ascend910B1
python3 -m pytest "$op/tests/test_spherical_harmonics_ylm.py" -q
cmake -S "$op" -B "build/$op" -DBUILD_TESTS=OFF && cmake --build "build/$op" -j4
work=$(mktemp -d)
bash scripts/package_opp.sh --soc="$soc" --require-all --framework=tf --out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 验证结果与未测范围

- **验证环境**：Linux `aarch64` / Ascend 910B3（逻辑设备 `0`，编译目标 `--soc=Ascend910B1` / `dav-2201`）/ CANN `9.0.0` / GCC `9.4.0` / Python `3.11.4` / `pytest 8.3.2` / GTest `1.10.0`。
- **Python 参考测试**：`pytest md/judgeuser_team/spherical_harmonics_ylm/tests/test_spherical_harmonics_ylm.py -q` → **`16 passed`**。
- **ASC 直调编译与 CTest**：`libspherical_harmonics_ylm_kernel.so`（完整多 Regime 内核）与 `libspherical_harmonics_ylm_host.so` 编译链接通过，CTest **`2/2 passed`**（`spherical_harmonics_ylm_reference` + `spherical_harmonics_ylm_ut`）。
- **OPP 严格打包与实机烟测**：`spherical_harmonics_ylm_custom_opp_ubuntu_aarch64.run`（SHA-256: `01a9a649f3dfd926cb4cbe4714239ed69f90923aa00100eff5d499a0c4de7ddb`），`scripts/verify_opp_package.sh` 结果 **`install=passed`、`smoke=passed`**（6 组 ACLNN 用例全过：覆盖 `lmax=0..4`、极点、非对齐 `K=13`，球谐平方和不变式最大相对误差 `1.04e-07` 至 `1.04e-06`）。
- **未测范围**：`Ascend910C`、`Ascend950PR_9579` 未测；本 README 未报告性能加速比（OPP 入口直接调用 `NsSphericalHarmonicsYlm::EvalVecL12Compact`、`EvalVecL3`、`EvalVecL4` 等真实向量内核）。
