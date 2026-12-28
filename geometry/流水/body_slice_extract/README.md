<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# body_slice_extract

## 1. 功能与工业应用场景

`BodySliceExtract` 面向三维体素网格、CAD 扫描体数据与医学/工业三维场数据的批量子体切片提取，支持按批次独立起点 `starts[B, 3]`、步长 `steps[B, 3]`（含正/负步长）和窗口大小 `sizes[B, 3]` 从 `x[B, D1, D2, D3]` 提取子体 `y[B, S1, S2, S3]`，提供 `crop`（裁剪）与 `pad`（越界填充 `pad_value`）两种边界模式。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[B, D1, D2, D3]` | `float32`, `float16` | `ND` | 批量三维体数据 |
| Input | `starts`, `sizes`, `steps` | `[B, 3]` | `int32` | `ND` | 每样本三轴起始下标、尺寸与步长 |
| Attr | `pad_mode`, `pad_value` | scalar | `int64`, `float` | — | `0`: crop、`1`: pad；越界填充值 |
| Attr | `s1`, `s2`, `s3` | scalar | `int64` | — | 输出子体三轴尺寸 |
| Output | `y` | `[B, s1, s2, s3]` | 同 `x` | `ND` | 提取后的三维子体 |

精度要求：纯数据重排/越界填充，`max_abs_err = 0.0`。支持芯片：`Ascend910B1` / `Ascend910B` 系列（内部采用 `MIX_AIC_1_2` + `AIV_ONLY` 双 TilingKey）。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_body_slice_extract.py`。在仓根执行：

```bash
op=geometry/body_slice_extract
soc=Ascend910B1
export MATCHEM_REQUIRE_CANN=1
bash build.sh "$op" --soc="$soc" --test --ut=required -j4
(cd "$op" && python3 -m pytest tests -q)
work=$(mktemp -d)
bash build.sh --package --package-require-all --framework=tf --soc="$soc" --package-out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 实机验证记录

- 验证环境：Linux aarch64 / Ascend 910B4（device `0`，编译目标 `--soc=Ascend910B1`）/ CANN `9.2.2`
- 仓级门禁：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q`（`68 passed, 1 skipped`）及 `geometry/common/test_geometry_opp.py`（`5 passed`）通过
- 算子构建与测试：`MATCHEM_REQUIRE_CANN=1 bash build.sh geometry/body_slice_extract --clean --soc=Ascend910B1 --test --ut=required -j4` 与 `(cd geometry/body_slice_extract && python3 -m pytest tests -q)`（`4 passed`）通过
- OPP 打包与实机烟测：`body_slice_extract_custom_opp_ubuntu_aarch64.run`（SHA-256: `f94f3c618183080d248cc5773be4f954932490de81a0385f692e935c0c2fe9aa`），`install=passed`、`smoke=passed`（7 组 ACLNN 零误差用例覆盖 `MIX_AIC_1_2` 微块/越界 pad/跨步2 与 `AIV_ONLY` 全平面/2D行/3D子块/负步长回退路径）
- 未测试芯片：`Ascend910C`、`Ascend950PR_9579`（仅完成 `Ascend910B1` / 910B4 实机验证）
