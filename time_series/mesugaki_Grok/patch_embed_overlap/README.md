<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# PatchEmbedOverlap — 时序重叠分块算子

## 概述

`PatchEmbedOverlap` 面向 PatchTST、iTransformer 及一维时序卷积模型的前置切块层，将输入长序列 `x`（`[B, C, L]`，float32）按步长 `stride` 切分为连续存储的重叠块张量 `z`（`[B, C, P, D]`，`D = patch_len`），并输出块完整性标记 `pad_mask`（`[B, C, P]`，int8）。当 `L < patch_len` 时按 `pad`（`zero` 或 `last`）生成单个补齐块并置 `pad_mask = 0`；当 `L >= patch_len` 时按 `floor((L - patch_len) / stride) + 1` 切分并丢弃尾部不足一块的样本。

## 核心实现特性

- **四态最优路径分派**：区分短序列补齐（Regime A）、`stride == patch_len` 整除零重排恒等直拷（Regime B）、32B 对齐重叠 `vcopy` 流式引擎（Regime C）与非对齐分组 `vgather` 引擎（Regime D）。
- **整除核数对齐调度**：Host 侧按可用 AI Core 约数对齐分核，保持 L2 局部性并消除小尺寸二波次抖动。
- **位精确搬运**：全程无算术舍入，完整保留输入 `NaN`。

## 构建与测试

```bash
bash build.sh --soc=Ascend910B1 --test time_series/mesugaki_Grok/patch_embed_overlap
python3 -m pytest -q time_series/mesugaki_Grok/patch_embed_overlap/tests/test_patch_embed_overlap.py
```

## 验证边界说明

- 本次提交通过了本地 CANN 9.0.0（`--soc=Ascend910B1`）编译、`examples/test_aclnn_patch_embed_overlap.cpp` 链接、Host 参数校验 CTest 以及纯 NumPy 参考单测。
- 核心设备内核来自第二届石油和化工行业人工智能创新大赛算子赛道在 Ascend 910B4（CANN 9.0.0）上通过全部官方精度与性能评测用例的获奖实现；当前仓库标准 OPP `.run` 安装与物理 NPU 冒烟待在 NPU 机器上补充执行。
