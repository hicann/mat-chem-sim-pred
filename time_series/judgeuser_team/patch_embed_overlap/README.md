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

`PatchEmbedOverlap` 面向 PatchTST、iTransformer 等工业时序模型的切块嵌入预处理，将长序列 `x[B, C, L]` 按块长 `patch_len` 与步长 `stride` 切分为定长重叠块 `z[B, C, P, D]`（`D = patch_len`）及完整性掩码 `pad_mask[B, C, P]`（完整块为 `1`，`L < patch_len` 补齐块为 `0`，补齐支持 `zero`/`last`）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[B, C, L]` | `float32` | `ND` | 批量多通道时序输入 |
| Attr | `patch_len` | scalar | `int64` | — | 块长，范围 `[2, 512]`，默认 `16` |
| Attr | `stride` | scalar | `int64` | — | 步长，范围 `[1, patch_len]`，默认 `8` |
| Attr | `pad` | scalar | `string` | — | `{"zero", "last"}`，默认 `"zero"` |
| Output | `z` | `[B, C, P, D]` | `float32` | `ND` | `L < patch_len` 时 `P=1`；否则 `P=(L-patch_len)//stride+1` |
| Output | `pad_mask` | `[B, C, P]` | `int8` | `ND` | 完整为 `1`，补齐为 `0` |

精度要求：`z` 按位搬运/补齐（含 `NaN` 透传），`pad_mask` 逐位精确。支持芯片：`Ascend910B`。

## 3. 验证命令

```bash
op=time_series/judgeuser_team/patch_embed_overlap
soc=Ascend910B1
python3 -m pytest "$op/tests/test_patch_embed_overlap.py" -q
cmake -S "$op" -B "build/$op" -DBUILD_TESTS=OFF && cmake --build "build/$op" -j4
work=$(mktemp -d)
bash scripts/package_opp.sh --soc="$soc" --require-all --framework=tf --out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 验证结果与未测范围

- **验证环境**：Linux `aarch64` / Ascend 910B3（逻辑设备 `0`，编译目标 `--soc=Ascend910B1` / `dav-2201`）/ CANN `9.0.0` / GCC `9.4.0` / Python `3.11.4` / `pytest 8.3.2` / GTest `1.10.0`。
- **Python 参考测试**：`pytest time_series/judgeuser_team/patch_embed_overlap/tests/test_patch_embed_overlap.py -q` → **`16 passed`**。
- **ASC 直调编译与 CTest**：`libpatch_embed_overlap_kernel.so`（完整多 Regime 内核）与 `libpatch_embed_overlap_host.so` 编译链接通过，CTest **`2/2 passed`**（`patch_embed_overlap_reference` + `patch_embed_overlap_ut`）。
- **OPP 严格打包与实机烟测**：`patch_embed_overlap_custom_opp_ubuntu_aarch64.run`（SHA-256: `55dff28da22fcafd6b8593c8b479b44cd68f92a16a790becd41cf789d66c5550`），`scripts/verify_opp_package.sh` 结果 **`install=passed`、`smoke=passed`**（7 组 ACLNN 用例全过：整除、重叠去尾、`pad="last"`/`"zero"` 短序列补齐、非对齐 `C=63`、NaN 透传、最长单块 `L=512`，均 `mismatch=0, mask_diff=0`）。
- **未测范围**：`Ascend910C`、`Ascend950PR_9579` 未测；本 README 未报告性能加速比（OPP 入口复用 `NsPeo::RunGeneralFallbackDevice` 真实设备端实现）。
