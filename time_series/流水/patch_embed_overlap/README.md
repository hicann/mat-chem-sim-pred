<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# patch_embed_overlap

## 1. 功能与工业应用场景

`PatchEmbedOverlap` 面向 PatchTST、Chronos、工业传感长时序 Transformer 等模型的输入分块阶段，将输入张量 `x[B, C, L]` 按分块长度 `patch_len` 和步长 `stride` 切分为重叠或非重叠分块 `z[B, C, P, patch_len]`，并在序列长度不足单块（`L < patch_len`）时按 `pad_mode`（`0` 零填充 / `1` 末值填充）补齐并输出有效掩码 `pad_mask[B, C, P]`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[B, C, L]` | `float32` | `ND` | 输入多通道批序列 |
| Attr | `patch_len` | scalar | `int64` | — | 分块长度（`> 0`） |
| Attr | `stride` | scalar | `int64` | — | 分块步长（`> 0`） |
| Attr | `pad_mode` | scalar | `int64` | — | `0`: zero pad；`1`: last-value pad |
| Output | `z` | `[B, C, P, patch_len]` | `float32` | `ND` | 分块结果，`P = 1 (L < patch_len)` 或 `floor((L - patch_len) / stride) + 1` |
| Output | `pad_mask` | `[B, C, P]` | `uint8` | `ND` | `0` 表示发生了短序列补齐，`1` 表示完整有效分块 |

精度要求：纯数据重排/补齐操作，`z` 要求 `max_abs_err = 0`（透传 `NaN`），`pad_mask` 要求 `mismatch_count = 0`。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_patch_embed_overlap.py`。在仓根执行：

```bash
op=time_series/patch_embed_overlap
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
- 仓库契约与静态检查：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q` 全部通过。
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/patch_embed_overlap --soc=Ascend910B1 --test --ut=required -j4` 通过（`patch_embed_overlap_ut` C++ GTest + `patch_embed_overlap_reference` Python pytest 全部通过）。
- 严格 OPP 打包与实机 ACLNN 验证：`bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1` 生成 `patch_embed_overlap_custom_opp_ubuntu_aarch64.run`（SHA-256 `07000bb9fc7478457874128bb6deba0758d95addb66122303b57163f1444bc21`）；`bash scripts/verify_opp_package.sh ... 0` 在隔离安装目录链接 `libcust_opapi.so` 并执行 ACLNN 实机校验（覆盖重叠、短序列零填充/末值填充、非对齐与大序列路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
