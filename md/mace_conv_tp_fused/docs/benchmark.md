<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# Benchmark

贡献阶段：**新增功能首次适配**。以下为当时环境的历史测量，命令从[算子目录](../README.md)执行。

## 基线与口径

- **基线**：`e3nn.o3.TensorProduct`（e3nn 0.4.4，连接 `uvu`、外部权重）在同一台 NPU 上 eager
  执行。融合算子的替换对象就是它，所以不提供 CPU 基线。
- **计时口径**：`resident_e2e`。输入已在设备上，统计一次前向 + 一次反向的墙钟；融合算子一侧
  包含边属性与系数矩阵的收缩、它的转置和 Host 侧的下发，e3nn 一侧包含它自己的全部算子。
  每次计时前后 `torch.npu.synchronize()`，预热 3 次，取 10 次的中位数。H2D / D2H 不计入。
- **输入**：固定随机种子 20261215 的标准正态输入，float32；边数取 54,986 和 109,980
  （MACE-OFF24 液态水体系在 batch 4 下的典型边数）。
- **规格**：MACE-OFF24_medium 的两个 `conv_tp`，见 `tests/benchmark_mace_conv_tp_fused.py` 的 `SPECS`。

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
python tests/benchmark_mace_conv_tp_fused.py <build_dir> 0 54986 109980
```

结果同时写入 `tests/benchmark_mace_conv_tp_fused.json`。

## 结果

| 规格 | 边数 E | e3nn eager（resident e2e） | 融合算子（resident e2e） | 加速比 | max_abs_err out / grad_x / grad_y / grad_w |
|---|---:|---:|---:|---:|---|
| interaction 0 | 54,986 | 13.736 ms | 3.887 ms | 3.53x | 5.7e-06 / 1.1e-05 / 1.5e-05 / 1.5e-05 |
| interaction 0 | 109,980 | 27.712 ms | 7.381 ms | 3.75x | 7.6e-06 / 1.5e-05 / 1.5e-05 / 1.1e-05 |
| interaction 1 | 54,986 | 78.454 ms | 12.880 ms | 6.09x | 7.6e-06 / 1.1e-05 / 2.3e-05 / 1.1e-05 |
| interaction 1 | 109,980 | 154.610 ms | 25.387 ms | 6.09x | 5.7e-06 / 1.1e-05 / 2.3e-05 / 1.1e-05 |

`max_abs_err` 是融合算子与 e3nn eager 在同一输入上的最大绝对差。

## 未测项

- `kernel` / `event_compute` 口径（只统计 kernel 时间）和 `cold_e2e` 口径（含 H2D / D2H）没有单独测。
- 没有测端到端 MACE 模型的步时；这里的加速比只对应 `conv_tp` 这一段。
- 没有在 Ascend 910C / 950 上构建或运行，数据只代表上表环境。
