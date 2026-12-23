<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# time_series — 时序预测、监测与控制算子

时序算子用于研发阶段的模型训练与验证，以及生产阶段的预测、异常监测和滚动控制。图学习、点云与分子几何、PID 整定不在本族范围。

版本 `9f38c41` 共 **34 个算子**。统一构建默认包含 16 个，跳过 [MATCHEM_SKIP_OPERATORS](../cmake/variables.cmake) 中列出的 18 个。构建状态不代表各芯片的测试结果。暂缓构建的算子仍保留源码、参考测试和历史报告。

## 常规构建（16）

| 任务 | 算子 |
|---|---|
| 序列递推 | [selective_scan_1d](selective_scan_1d/README.md)、[gated_deltanet_chunk_scan_fused](gated_deltanet_chunk_scan_fused/README.md) |
| 注意力与频域 | [reformer_lsh_bucket_sort](reformer_lsh_bucket_sort/README.md)、[moirai2_partial_rotary_qk_fused](moirai2_partial_rotary_qk_fused/README.md)、[fused_rfft_spectral_filter](fused_rfft_spectral_filter/README.md) |
| Kairos 分块 | [kairos_dynamic_patch_split_fused](kairos_dynamic_patch_split_fused/README.md)、[kairos_patch_metadata_expand_fused](kairos_patch_metadata_expand_fused/README.md) |
| 统计预测 | [ets_holt_winters_damped_scan_fused](ets_holt_winters_damped_scan_fused/README.md)、[theta_ses_drift_scan_fused](theta_ses_drift_scan_fused/README.md)、[hierarchical_forecast_mint_reconcile_fused](hierarchical_forecast_mint_reconcile_fused/README.md) |
| 概率预测 | [gaussian_mixture_crps_grad_fused](gaussian_mixture_crps_grad_fused/README.md)、[quantile_huber_monotonic_rearrange_grad_fused](quantile_huber_monotonic_rearrange_grad_fused/README.md)、[toto2_quantile_sort9_fused](toto2_quantile_sort9_fused/README.md) |
| 监测与控制 | [batched_kalman_filter_rollout_fused](batched_kalman_filter_rollout_fused/README.md)、[cusum_alarm_batch_fused](cusum_alarm_batch_fused/README.md)、[mpc_box_projected_rollout_fused](mpc_box_projected_rollout_fused/README.md) |

## 暂缓构建（18）

| 任务 | 算子 |
|---|---|
| 状态空间模型 | [s6scan_fused](s6scan_fused/README.md)、[mamba2_ssd_chunk_scan](mamba2_ssd_chunk_scan/README.md)、[mamba2_ssd_chunk_scan_grad](mamba2_ssd_chunk_scan_grad/README.md) |
| 循环网络与矩阵记忆 | [cfc_scan_fused](cfc_scan_fused/README.md)、[cornn_scan_fused](cornn_scan_fused/README.md)、[ltc_scan_fused](ltc_scan_fused/README.md)、[sru_scan_fused](sru_scan_fused/README.md)、[unicornn_scan_fused](unicornn_scan_fused/README.md)、[tirex_slstm_cell](tirex_slstm_cell/README.md)、[mlstm_chunkwise_matrix_memory](mlstm_chunkwise_matrix_memory/README.md) |
| 自相关与注意力 | [autocorr_fused_aggregate](autocorr_fused_aggregate/README.md)、[autoformer_inference_aggregate_fused](autoformer_inference_aggregate_fused/README.md)、[reformer_lsh_qkv_gather](reformer_lsh_qkv_gather/README.md) |
| 特征变换与周期聚合 | [fused_kan_spline_basis_linear](fused_kan_spline_basis_linear/README.md)、[fused_revin_patch_unfold_linear](fused_revin_patch_unfold_linear/README.md)、[timesnet2d_period_fold_aggregate](timesnet2d_period_fold_aggregate/README.md) |
| 异常检测与矩阵求逆 | [anomaly_association_discrepancy_kl_fused](anomaly_association_discrepancy_kl_fused/README.md)、[batch_spd_inv_fp32](batch_spd_inv_fp32/README.md) |

## 构建与测试

以 `selective_scan_1d` 为例，在仓库根目录运行以下命令。构建需要 CANN，请按目标芯片设置 `--soc`。Python 参考测试可单独运行，不验证 NPU 上的执行结果。

```bash
bash build.sh --soc=Ascend910B1 time_series/selective_scan_1d
python3 -m pytest -q time_series/selective_scan_1d/tests/test_selective_scan_1d.py
```

单算子的构建目录为 `build/time_series/<op>`。部分旧版 `tests/validate_benchmark.py` 需要 `*_kernel.so` 和 `*_host.so`，而[统一 CMake 宏](../cmake/operator.cmake) 定义的目标是 `*_kernel_lib` 和 `*_op_def`。复现旧版基准前，请核对库名、接口和路径。

## 历史实测：第一批 10 个算子

以下两表记录原测试环境下的结果，并非当前版本的复测数据。第一批算子在 Ascend 910B3 上与 TorchAir 的对比见[测试报告](docs/torchair_first_batch_report.md)。

| 算子 | 模型或模型族 | 融合或替换的计算 | 加速比 |
|---|---|---|---|
| [selective_scan_1d](selective_scan_1d/README.md) | Mamba / SSM | 将 torch_npu 中 Python loop + 多小算子的 selective scan 融合为单算子 | Mamba block E2E `9.02x`；真实 validation loop `10.22x` |
| [s6scan_fused](s6scan_fused/README.md) | S6 / Mamba-style SSM | 融合 selective SSM recurrence | component `136.56x`；E2E `44.15x` |
| [autocorr_fused_aggregate](autocorr_fused_aggregate/README.md) | Autoformer | 融合 lag scoring/top-k/softmax/aggregation | validation loop `10.06x`；aggregation `28.06x` |
| [batch_spd_inv_fp32](batch_spd_inv_fp32/README.md) | Koopa / DMD | 将 `torch.linalg.lstsq` CPU fallback 改为 on-device Gram inverse | DMD `12823.56x`；Koopa E2E `602.19x` |
| [tirex_slstm_cell](tirex_slstm_cell/README.md) | TiRex / xLSTM | 融合 sLSTM recurrent cell | layer/E2E `10.46x`；cell `14.31x-16.7x` |
| [cfc_scan_fused](cfc_scan_fused/README.md) | CfC / continuous-time RNN | 融合无法并行化的 per-timestep recurrence | component `84.83x`；E2E `70.26x` |
| [cornn_scan_fused](cornn_scan_fused/README.md) | coRNN | 融合二阶 oscillator recurrence | component `56.73x`；E2E `54.15x` |
| [sru_scan_fused](sru_scan_fused/README.md) | SRU / recurrent scan | 融合 input-only gate + peephole recurrence | component `163.48x`；E2E `71.46x` |
| [unicornn_scan_fused](unicornn_scan_fused/README.md) | UnICORNN | 融合 diagonal oscillatory recurrence | component `160.68x`；E2E `100.43x` |
| [ltc_scan_fused](ltc_scan_fused/README.md) | LTC / continuous-time RNN | 融合 `K * L` ODE unfold recurrence | component `82.44x`；E2E `76.90x` |

## 历史实测：Reformer / Autoformer 推理算子

| 算子 | 模型 | 融合的计算 | ETTh1 完整测试集 B32 |
|---|---|---|---|
| [reformer_lsh_bucket_sort](reformer_lsh_bucket_sort/README.md) | Reformer | 一次完成稳定 LSH 分桶排序、sticker 和 inverse 构造 | `1558.82 -> 682.56 ms`，降低 `56.21%` |
| [autoformer_inference_aggregate_fused](autoformer_inference_aggregate_fused/README.md) | Autoformer | 融合均值归约、TopK、softmax、循环移位和加权聚合 | `720.53 -> 606.95 ms`，降低 `15.76%` |
| [reformer_lsh_qkv_gather](reformer_lsh_qkv_gather/README.md) | Reformer | 复用同一份 LSH index 同时整理 query/key 和 value | `1551.12 -> 1337.96 ms`，降低 `13.74%` |

## 性能口径

多数测试以 PyTorch 和 torch_npu 在 NPU 上执行相同子图的耗时为基线。

`BatchSpdInvFp32` 的基线包含 CPU 回退。当时 Koopa 使用的 `torch.linalg.lstsq` 不支持 NPU，TorchAir 也无法将这条路径编译成完整的 NPU 图。改用该算子后，DMD 求解全程在 NPU 上运行。表中的 DMD 和 Koopa 端到端加速比分别对应 `B32,m7,E128` 和 `seq336,pred96,B32`。

## 交付结构

以下是[贡献指南](../CONTRIBUTING.md)中的常见组织方式。算法、接口与验证说明也可合并到算子 README，具体文件以各目录为准。

```text
<op>/
├── CMakeLists.txt
├── README.md
├── docs/
│   ├── algorithm.md
│   ├── api_reference.md
│   ├── benchmark.md
│   └── test_report.md
├── op_host/
├── op_kernel/
├── examples/
└── tests/
```

使用大模型辅助开发时，可参考 [CANN 算子提示词模板](CANN_OPERATOR_LLM_PROMPT_TEMPLATE.md)，从需求和接口定义开始，逐步完成 Host 与 tiling、Ascend C 实现、编译、NPU 精度验证、性能优化、模型集成和提交审查。
