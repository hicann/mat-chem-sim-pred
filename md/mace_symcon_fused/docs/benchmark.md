<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# Benchmark

贡献阶段：**新增功能首次适配**。以下为当时环境的历史测量，命令从[算子目录](../README.md)执行。

## 基线与口径

- **基线**：MACE（mace-torch 0.3.17）`SymmetricContraction` 的纯 torch 回退，在同一台 NPU 上 eager
  执行。融合算子的替换对象就是它，所以不提供 CPU 基线。
- **规格**：MACE-OFF24_medium 两个 `symmetric_contractions` 的 irreps（`products.0` 输出
  `128x0e+128x1o`，`products.1` 输出 `128x0e`，输入都是 `128x0e+128x1o+128x2e+128x3o`），correlation 3，
  10 个元素；权重是随机初始化的。
- **计时口径**：`resident_e2e`。输入已在设备上，统计一次前向 + 一次反向的墙钟；两侧都包含按元素
  排序和布局变换。每次计时前后 `torch.npu.synchronize()`，预热 3 次，取 10 次的中位数。H2D / D2H 不计入。
- **输入**：固定随机种子 20261215 的标准正态 float32；行数取 1,272 和 3,072
  （MACE-OFF24 液态水体系在 batch 8 下的节点数）。

## 环境

| 项 | 值 |
|---|---|
| 设备 | Ascend 910B（`Ascend910_9362`） |
| CANN | 9.0.0 |
| SOC_VERSION | `Ascend910B1` |
| torch / torch_npu | 2.9.0 / 2.9.0 |
| dtype | float32 |

## 命令

```bash
python tests/benchmark_mace_symcon_fused.py <build_dir> 0 1272 3072
```

结果同时写入 `tests/benchmark_mace_symcon_fused.json`。

## 结果

| 规格 | 行数 R | MACE torch 回退（resident e2e） | 融合算子（resident e2e） | 加速比 | max_abs_err out / grad_x |
|---|---:|---:|---:|---:|---|
| products_0 | 1,272 | 53.469 ms | 11.896 ms | 4.49x | 8.6e-06 / 2.9e-06 |
| products_0 | 3,072 | 141.555 ms | 25.289 ms | 5.60x | 8.6e-06 / 3.3e-06 |
| products_1 | 1,272 | 14.323 ms | 3.232 ms | 4.43x | 6.7e-06 / 2.4e-06 |
| products_1 | 3,072 | 38.264 ms | 6.713 ms | 5.70x | 9.5e-06 / 1.9e-06 |

`max_abs_err` 是融合算子与 MACE 回退在同一输入上的最大绝对差。

## 未测项

- `kernel` / `event_compute` 口径（只统计 kernel 时间）和 `cold_e2e` 口径（含 H2D / D2H）没有单独测。
- 没有用预训练权重测端到端 MACE 模型的步时；这里的加速比只对应对称收缩这一段。
- 没有在 Ascend 910C / 950 上构建或运行，数据只代表上表环境。
