<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# BucketPackMask (`time_series/像是气球一样四处撞/bucket_pack_mask`)

## 功能说明

`BucketPackMask` 将 CSR 压缩存储的变长多通道时序序列按升序桶边界 `boundaries[K]` 归类打包到定长连续张量中，同时输出有效性掩码 `mask`、原序列逆映射起始行偏移 `inverse` 及各非空桶实际有效行数 `caps`，广泛用于化工/能源传感器变长序列批处理与 FlashAttention 变长打包场景。

- **输入**：
  - `seqs[N, C]`：`float32` / `float16`（`ND`），所有变长序列按顺序拼接。
  - `offsets[B + 1]`：`int32`（`ND`），单调非递减 CSR 偏移数组，`offsets[0] == 0`、`offsets[B] == N`。
  - `boundaries[K]`：`int32`（`ND`），严格递增正整数桶上限（`1 <= K <= 16`）。
- **输出**：
  - `packed[G, cap, C]`：与 `seqs` 同 dtype，仅保留非空桶（`G <= K`），统一对齐到最大桶容量 `cap = max_g(caps[g])`，尾部填充 `pad_value`；当无有效序列入桶时 `G = 0, cap = 0`。
  - `mask[G, cap]`：`int8`，有效位置为 `1`，填充位置为 `0`。
  - `inverse[B]`：`int32`，入桶序列在展平视图 `[G * cap, C]` 中的起始行号；零长序列或长度超过 `boundaries[-1]` 的序列置 `-1`。
  - `caps[G]`：`int32`，每个非空桶的实际有效行数。
- **属性**：
  - `pad_value`（`float`，默认 `0.0`）：桶内尾部的填充标量（`float16` 路径按 IEEE 754 就近舍入到偶数编码），原始数据全程按位搬运保留 `NaN`。

## 实现与优化要点

- **纯 AIV 核与三档路由**（`KERNEL_TYPE_AIV_ONLY`）：
  - `kPathEmpty`：全空/全超界场景（`G = 0`）多核并行写 `-1` 至 `inverse`。
  - `kPathDenseSingle`：单非空满桶场景（`G = 1, cap == N >= 256`）多核分片块搬运 `seqs -> packed`、硬件 `vector_dup` 写全 `1` 掩码并流式生成 `inverse`。
  - `kPathGeneralPack`：通用多桶打包路径，支持任意非对齐通道 `C`、FP32/FP16、`NaN` 透传与零长/超界序列过滤。
- **动态形状与安全校验**：OPP `InferShape` 对数据依赖维度 `G / cap` 输出 `-1`，`TilingFunc` 基于调用方目标输出形状做防溢出边界校验并生成执行计划。

## 构建与验证

```bash
# 1. 仓库契约与独立 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut time_series/像是气球一样四处撞/bucket_pack_mask/tests -q

# 2. 常规构建与 CTest
MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/bucket_pack_mask --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与隔离实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/bpm_opp time_series/像是气球一样四处撞/bucket_pack_mask
bash scripts/verify_opp_package.sh /tmp/bpm_opp /tmp/bpm_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `74 passed, 1 skipped` | `python3 -m pytest tests/ut time_series/像是气球一样四处撞/bucket_pack_mask/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/bucket_pack_mask --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_bucket_pack_mask` 通过 |
| OPP 产包 | `passed` | `bucket_pack_mask_custom_opp_ubuntu_aarch64.run`，`sha256=52e0ddd34d9dcabb2fc2e5f5d68493088ceadc7bd76b4e90761a033baef172e9` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证 FP32/FP16 多桶、NaN 透传、全空超界、单满桶多核及非法参数拒绝全部通过 |
