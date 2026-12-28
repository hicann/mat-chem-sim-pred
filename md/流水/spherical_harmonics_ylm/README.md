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

`SphericalHarmonicsYlm` 面向 SO(3) 等变机器学习分子势（MACE / NequIP / Allegro / GemNet）的方向编码阶段，对单位方向向量张量 `direction[B, N, K, 3]` 计算 $l = 0, \dots, l_{\max}$（$l_{\max} \in [0, 4]$）的全部 $(l_{\max}+1)^2$ 个实球谐函数分量 $Y_l^m(\hat{r})$（无 Condon-Shortley 相位，按 $l$ 递增、同阶内 $m = -l, \dots, l$ 排布）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `direction` | `[B, N, K, 3]` | `float32` | `ND` | 单位方向向量 $(x, y, z)$ |
| Attr | `lmax` | scalar | `int64` | — | 最大球谐阶数（`0 <= lmax <= 4`） |
| Output | `ylm` | `[B, N, K, (lmax+1)^2]` | `float32` | `ND` | 实球谐展开分量 |

精度阈值：`max_abs_err < 1e-4`、`max_rel_err < 1e-4`，在南北极点 $(0, 0, \pm 1)$ 及近极点处保持数值有限且满足球谐平方和恒等式。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_spherical_harmonics_ylm.py`。在仓根执行：

```bash
op=md/spherical_harmonics_ylm
soc=Ascend910B1
export MATCHEM_REQUIRE_CANN=1
bash build.sh "$op" --soc="$soc" --test --ut=required -j4
(cd "$op" && python3 -m pytest tests -q)
work=$(mktemp -d)
bash build.sh --package --package-require-all --framework=tf --soc="$soc" --package-out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 验证记录

- 目标环境：Ascend 910B4（逻辑设备 `0`），CANN `9.2.2`，编译目标 `Ascend910B1`，Python `3.12.16` / `pytest 9.2.0` / `numpy 2.5.5`。
- 仓库契约与静态检查：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q`（`68 passed, 1 skipped`）全部通过。
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh md/spherical_harmonics_ylm --soc=Ascend910B1 --test --ut=required -j4` 通过（2/2 CTest passed，单目录 pytest `10 passed`）。
- 严格 OPP 打包与实机 ACLNN 验证：`spherical_harmonics_ylm_custom_opp_ubuntu_aarch64.run`（SHA-256 `c925f8ef11ba91433dd9aef7d89d0970cdd7abbe7dd604c11298ef218727beb0`），`verify_opp_package.sh ... 0` 执行 6 组实机用例（覆盖 `lmax=0/1/2/3/4`、单元素、短序列、非对齐与大批量流式路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
