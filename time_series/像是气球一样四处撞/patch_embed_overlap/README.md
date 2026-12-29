<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# patch_embed_overlap（PatchEmbedOverlap）

面向 PatchTST、iTransformer 等时序基础模型入口的重叠切块嵌入算子。将形状为 `[B, C, L]` 的多通道时间序列按块长 `patch_len` 与步长 `stride` 切分为连续输出 `[B, C, P, D]`（`D = patch_len`），同时生成块完整性掩码 `pad_mask[B, C, P]`。

## 算子接口

| 类型 | 名称 | 形状 | dtype | 格式 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 输入 | `x` | `[B, C, L]` | `float32` | `ND` | 输入时间序列，`B <= 4096`、`C <= 64`、`L in [1, 4096]` |
| 输出 | `z` | `[B, C, P, D]` | `float32` | `ND` | 连续输出块张量，`D = patch_len` |
| 输出 | `pad_mask` | `[B, C, P]` | `int8` | `ND` | 完整块为 `1`，补齐块为 `0` |
| 属性 | `patch_len` | 标量 | `int` | — | 块长，范围 `[2, 512]`，默认 `16` |
| 属性 | `stride` | 标量 | `int` | — | 步长，范围 `[1, patch_len]`，默认 `8` |
| 属性 | `pad_mode` | 标量 | `int` | — | `0` 表示零填充（`zero`，默认），`1` 表示末值填充（`last`），仅在 `L < patch_len` 时生效 |

语义约定：

- 当 `L >= patch_len` 时，`P = (L - patch_len) // stride + 1`（向下取整，丢弃不足一块的尾部），`z[b, c, p, d] = x[b, c, p * stride + d]`，`pad_mask` 全为 `1`。
- 当 `L < patch_len` 时，`P = 1`，有效区间 `[0, L)` 原样搬运，补齐区间 `[L, patch_len)` 按 `pad_mode` 填 `0` 或 `x[b, c, L - 1]`，`pad_mask` 全为 `0`。
- 全程按位搬运，输入中的 `NaN` 按原位保留；输出规模上限 `B * C * P * D <= 2^27`。

## 核内优化路径

纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），Host 侧按形状与对齐特征静态分档：

- **非重叠连续快路径**：针对 `stride == patch_len`（或 `P == 1`）且 32B 对齐输入，分为单核直接拷贝（`SmallFlat`）、2–4 核多槽异步流水（`MidFlat`）与多核双缓冲流式搬运（`FlatStream`）。
- **短序列补齐快路径**：单行短序列分别采用硬件 `set_mov_pad_val` 零补齐、`vbrcb + vadds` 末值广播或 `vgather` 索引表补齐。
- **小规模与重叠快路径**：支持小尺寸单核 `vgather`、单位步长 `D=8` 倍增索引 `vgather`、非对齐小重叠 `D=6, stride=4` 双核 `vgather`、半重叠 `D=16, stride=8` 五槽环形 `vcopy`、长序列 `D=32, stride=16` 四段预取 `vcopy` 以及非对齐通道 `D=8, stride=3` 三相位 `vreducev2` 位掩码压缩。
- **通用回退路径**：覆盖所有合法 `(B, C, L, patch_len, stride, pad_mode)` 组合。

## 构建与验证

```bash
# 1. 仓库契约与 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut time_series/像是气球一样四处撞/patch_embed_overlap/tests -q

# 2. 常规构建与 CTest（需 CANN）
MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/patch_embed_overlap --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包、安装与实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/peo_opp time_series/像是气球一样四处撞/patch_embed_overlap
bash scripts/verify_opp_package.sh /tmp/peo_opp /tmp/peo_install 0
```

## 验证记录

验证环境：Ascend 910B3（`aarch64`，CANN `9.2.1`，`--soc=Ascend910B1`）。

| 检查项 | 结果 | 说明 |
| --- | --- | --- |
| 仓库契约与参考测试（`pytest`） | 通过（`82 passed, 1 skipped`） | 覆盖 `tests/ut` 与 `time_series/像是气球一样四处撞/patch_embed_overlap/tests` |
| 常规构建与直接示例（`build.sh`） | 通过 | `test_aclnn_patch_embed_overlap 0` 实机运行匹配参考 |
| OPP 打包（`build.sh --package`） | 通过 | `patch_embed_overlap_custom_opp_ubuntu_aarch64.run`（`sha256: 49bb416a2063481a849307ed7423acacad65897d35ca5eb73b595cf383f4e1ee`） |
| OPP 隔离安装与冒烟（`verify_opp_package.sh`） | `install=passed`、`smoke=passed` | 覆盖全部 11 条核内路径、`NaN` 透传及非法 `pad_mode` 拒绝 |
