<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# cg_tensor_product

## 1. 功能与工业应用场景

`CgTensorProduct` 面向 NequIP / MACE / Allegro / SevenNet 等 $SO(3)$ 等变图神经网络机器学习分子动力学势，基于 Clebsch-Gordan 路径权重 `w[P, 2*Lo+1, w1, w2]` 与路径描述表 `path[P, 4]` 对两路不可约特征 `a[BN, w1]`、`b[BN, w2]` 执行多路径双线性缩并并累加输出 `out[BN, out_width]`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `a` | `[BN, 2*l_1+1]` | `float32` | `ND` | 左操作数不可约特征 |
| Input | `b` | `[BN, 2*l_2+1]` | `float32` | `ND` | 右操作数不可约特征 |
| Input | `w` | `[P, 2*Lo+1, w1, w2]` | `float32` | `ND` | 路径缩并权重 |
| Input | `path` | `[P, 4]` | `int32` | `ND` | `[l_out, off_a, off_b, off_out]` 路径表 |
| Attr | `l_1`, `l_2`, `out_width` | scalar | `int64` | — | 输入阶数与输出总宽度 |
| Output | `out` | `[BN, out_width]` | `float32` | `ND` | 多路径缩并累加结果 |

精度阈值：`max_abs_err < 1e-3`（大规模 Cube 5-MAD 路径支持高动态范围累加与 `GetUserWorkspace` 暂存）。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_cg_tensor_product.py`。在仓根执行：

```bash
op=md/cg_tensor_product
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
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh md/cg_tensor_product --soc=Ascend910B1 --test --ut=required -j4` 通过（2/2 CTest passed，单目录 pytest `5 passed`）。
- 严格 OPP 打包与实机 ACLNN 验证：`cg_tensor_product_custom_opp_ubuntu_aarch64.run`（SHA-256 `e73fb747b94a15ace1588cf4c984b0a23a7b82193a24c3c08deb9b292635e23d`），`verify_opp_package.sh ... 0` 执行 7 组实机用例（覆盖 ScalarOne / RowOne / SmallSoa / Vbrcb3x3 / GeneralFallback 及 `BN=2048` Cube 5-MAD + `GetUserWorkspace` 路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
