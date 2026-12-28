<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# radial_basis_batch

## 1. 功能与工业应用场景

`RadialBasisBatch` 面向 MACE、NequIP、DimeNet 等分子动力学等变势函数的径向基编码，对距离矩阵 `d[B, N, K]` 与邻居索引 `idx[B, N, K]` 计算带多项式平滑截断包络 $(1 - r/r_c)^p$ 的球贝塞尔正弦径向基（支持 `float32`/`float16`、下界钳位 `r_min`、超截断与空槽 `idx == -1` 置零）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `d` | `[B, N, K]` | `float32`, `float16` | `ND` | 最小镜像距离 |
| Input | `idx` | `[B, N, K]` | `int32` | `ND` | 邻居索引（`-1` 为空槽） |
| Attr | `r_c`, `r_min` | scalar | `float` | — | 默认 `5.0`、`0.5`，满足 `0 <= r_min < r_c` |
| Attr | `N_b`, `p` | scalar | `int64` | — | `N_b ∈ [1, 16]`（默认 `8`），`p ∈ {4, 5}`（默认 `5`） |
| Output | `rbf` | `[B, N, K, N_b]` | 同 `d` | `ND` | 径向基特征 |

精度要求：Frobenius 相对误差 `float32 <= 1e-5`，`float16 <= 1e-3`。支持芯片：`Ascend910B`。

## 3. 验证命令

```bash
op=md/judgeuser_team/radial_basis_batch
soc=Ascend910B1
python3 -m pytest "$op/tests/test_radial_basis_batch.py" -q
cmake -S "$op" -B "build/$op" -DBUILD_TESTS=OFF && cmake --build "build/$op" -j4
work=$(mktemp -d)
bash scripts/package_opp.sh --soc="$soc" --require-all --framework=tf --out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 验证结果与未测范围

- **验证环境**：Linux `aarch64` / Ascend 910B3（逻辑设备 `0`，编译目标 `--soc=Ascend910B1` / `dav-2201`）/ CANN `9.0.0` / GCC `9.4.0` / Python `3.11.4` / `pytest 8.3.2` / GTest `1.10.0`。
- **Python 参考测试**：`pytest md/judgeuser_team/radial_basis_batch/tests/test_radial_basis_batch.py -q` → **`16 passed, 1 warning`**（warning 来自含 `NaN`/异常距离测试中参考实现 `np.sin` 的提示）。
- **ASC 直调编译与 CTest**：`libradial_basis_batch_kernel.so`（完整多 Regime 内核）与 `libradial_basis_batch_host.so` 编译链接通过，CTest **`2/2 passed`**（`radial_basis_batch_reference` + `radial_basis_batch_ut`）。
- **OPP 严格打包与实机烟测**：`radial_basis_batch_custom_opp_ubuntu_aarch64.run`（SHA-256: `1978b151f954fd556c69688cbe6895055bb7b49504363ef567b737b7f1a38280`），`scripts/verify_opp_package.sh` 结果 **`install=passed`、`smoke=passed`**（5 组 ACLNN 用例全过：`fp32_basic_nb8_p5 frob_rel=1.46e-07`、`fp32_nb1_p5 frob_rel=2.06e-07`、`fp32_nb16_p4_edges frob_rel=8.21e-08`、`fp32_unaligned_K13_nb13 frob_rel=1.70e-07`、`fp16_nb16_rc8 frob_rel=1.87e-04`）。
- **未测范围**：`Ascend910C`、`Ascend950PR_9579` 未测；本 README 未报告性能加速比（OPP 入口复用 `NsRadialBasis::RunGeneralDevice` 真实设备端实现）。
