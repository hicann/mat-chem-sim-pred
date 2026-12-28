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

`RadialBasisBatch` 面向机器学习分子动力学势（MACE / DimeNet / NequIP / SchNet）的径向基展开，对批量邻接距离矩阵 `d[B, N, K]` 与邻居索引 `idx[B, N, K]` 计算带多项式平滑截断包络 $(1 - r/r_c)^p$ 的球贝塞尔正弦径向基 $\phi_n(r) = \sqrt{\frac{2}{r_c - r_{\min}}} \frac{\sin(n\pi(r - r_{\min})/(r_c - r_{\min}))}{r - r_{\min}}$，并自动处理下界钳位（$r = \max(d, r_{\min})$）、零极限连续值、超截断短路置零与空邻居槽（`idx == -1`）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `d` | `[B, N, K]` | `float32`, `float16` | `ND` | 原子对距离 |
| Input | `idx` | `[B, N, K]` | `int32` | `ND` | 邻居原子索引（`-1` 为空槽） |
| Attr | `r_c`, `r_min` | scalar | `float` | — | 截断半径与下界（`0 <= r_min < r_c`） |
| Attr | `n_b`, `p` | scalar | `int64` | — | 径向基数（`> 0`）与多项式包络阶数（`>= 0`） |
| Output | `rbf` | `[B, N, K, n_b]` | 同 `d` | `ND` | 径向基特征张量 |

精度阈值：`float32` 下 `max_abs_err < 1e-4`、`max_rel_err < 1e-4`；空槽与 $r \ge r_c$ 精确置零。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_radial_basis_batch.py`。在仓根执行：

```bash
op=md/radial_basis_batch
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
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh md/radial_basis_batch --soc=Ascend910B1 --test --ut=required -j4` 通过（2/2 CTest passed，单目录 pytest `11 passed`）。
- 严格 OPP 打包与实机 ACLNN 验证：`radial_basis_batch_custom_opp_ubuntu_aarch64.run`（SHA-256 `51005158d30a9ab6d5bb8d8afbcd86c13d8a55b82db035333ce11dec37eae98b`），`verify_opp_package.sh ... 0` 在隔离目录链接 `libcust_opapi.so` 执行 6 组实机用例（覆盖单瓦片窄/宽、`N_b=1/8/13/16`、`p=4/5`、空槽与超截断置零及流水路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
