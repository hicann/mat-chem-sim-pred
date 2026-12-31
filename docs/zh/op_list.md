# 算子清单

仓库当前登记 **94 个 Ascend C 算子目录**，其中 **63 个纳入常规构建**，**31 个暂缓构建**。
构建范围以 [cmake/variables.cmake](../../cmake/variables.cmake) 的 `MATCHEM_OP_CATEGORIES` 和
`MATCHEM_SKIP_OPERATORS` 为准，可用 `bash build.sh --list` 核对。

六个算子族下，每个含 `CMakeLists.txt` 的直接子目录计为一个算子。同一目录的前向、反向和内部阶段不重复计数。共享目录和文末的 Python 项目单列。

“纳入”表示构建脚本会选择该算子。要确认某个芯片上的实际运行结果，请查阅算子测试报告和 [OPP 打包与安装验证](appendix/operator_standard.md#6-opp-打包与安装验证)。

新增或恢复算子时，按[贡献指南](../../CONTRIBUTING.md#新增算子准入)核对交付件和实测结果，再更新本页的目录状态、族统计及相应 README。

## 按族统计

| 算子族 | 目录数 | 纳入常规构建 | 暂缓构建 |
| --- | ---: | ---: | ---: |
| 分子动力学（`md`） | 19 | 12 | 7 |
| 偏微分方程（`pde`） | 3 | 0 | 3 |
| 图学习（`graph`） | 20 | 18 | 2 |
| 几何计算（`geometry`） | 6 | 5 | 1 |
| PID 整定（`pid`） | 12 | 12 | 0 |
| 时序预测（`time_series`） | 34 | 16 | 18 |
| **合计** | **94** | **63** | **31** |

## 分子动力学（md）

| 算子 | 功能 | 常规构建 |
| --- | --- | --- |
| [`deepmd_radial_env_descriptor_fused`](../../md/deepmd_radial_env_descriptor_fused/README.md) | 逐元素指数混合，不是完整的 DeepMD SeA 环境描述子 | 暂缓 |
| [`dissipative_particle_dynamics`](../../md/dissipative_particle_dynamics/README.md) | DPD 耗散粒子动力学 | 暂缓 |
| [`gaff2`](../../md/gaff2/README.md) | GAFF2 力场 | 暂缓 |
| [`lennard_jones`](../../md/lennard_jones/README.md) | Lennard-Jones 力场 | 暂缓 |
| [`mace_conv_tp_fused`](../../md/mace_conv_tp_fused/README.md) | MACE 等变张量积（conv_tp，`uvu` 外部权重）前向 / 反向融合 | 纳入 |
| [`mace_pbc_radius_neighbor_list`](../../md/mace_pbc_radius_neighbor_list/README.md) | PBC 半径近邻列表（内部 mask/emit/expand 多阶段） | 纳入 |
| [`mace_sma_bwd`](../../md/mace_sma_bwd/README.md) | MACE 消息链反传三组梯度（内部 edge/sender 多阶段） | 纳入 |
| [`mace_scatter_mul_add`](../../md/mace_scatter_mul_add/README.md) | MACE 消息乘法与 receiver CSR 聚合前向 | 纳入 |
| [`mace_sc_sparse_cg`](../../md/mace_sc_sparse_cg/README.md) | 稀疏 CG 前向（内部 gen-A/sparse-mm/tail2 多阶段） | 纳入 |
| [`mace_sc_bwd`](../../md/mace_sc_bwd/README.md) | 对称收缩反传（内部 Prepare/A/B 多阶段） | 纳入 |
| [`mace_symcon_fused`](../../md/mace_symcon_fused/README.md) | MACE 乘积基对称收缩（correlation 3）前向 / 反向融合 | 纳入 |
| [`mattergen_reorder_symmetric_edges`](../../md/mattergen_reorder_symmetric_edges/README.md) | MatterGen/GemNet 对称边重排与边属性展开（内部 prep/write） | 纳入 |
| [`mattergen_get_triplets`](../../md/mattergen_get_triplets/README.md) | 边关系三元组构造（内部 prep/write，归约顺序不作位级保证） | 纳入 |
| [`mattergen_sorted_csr_triplet_enumerate`](../../md/mattergen_sorted_csr_triplet_enumerate/README.md) | 已排序 CSR 三元组构造（内部 prep/write） | 纳入 |
| [`mattergen_ragged_dense_scatter`](../../md/mattergen_ragged_dense_scatter/README.md) | ragged 到 dense 零初始化与位拷贝（内部 zero/copy） | 纳入 |
| [`mattergen_gather_ragged_dense`](../../md/mattergen_gather_ragged_dense/README.md) | gather 与 ragged-dense 位拷贝融合（内部 zero/gather-copy） | 纳入 |
| [`pme`](../../md/pme/README.md) | PME 静电求和 | 暂缓 |
| [`shake`](../../md/shake/README.md) | SHAKE 约束算法 | 暂缓 |
| [`velocity_verlet`](../../md/velocity_verlet/README.md) | Velocity Verlet 积分器 | 暂缓 |

## 偏微分方程（pde）

| 算子 | 功能 | 常规构建 |
| --- | --- | --- |
| [`deeponet`](../../pde/deeponet/README.md) | DeepONet 深度算子网络推理 | 暂缓 |
| [`fno`](../../pde/fno/README.md) | FNO 傅里叶神经网络算子推理 | 暂缓 |
| [`pinn`](../../pde/pinn/README.md) | PINN 物理信息神经网络推理 | 暂缓 |

## 图学习（graph）

| 算子 | 功能 | 常规构建 |
| --- | --- | --- |
| [`attentional_aggregation_fused`](../../graph/attentional_aggregation_fused/README.md) | PyG AttentionalAggregation 的稳定 softmax 加权图池化 | 纳入 |
| [`csr_agnn_cosine_attention_aggregate_fused`](../../graph/csr_agnn_cosine_attention_aggregate_fused/README.md) | AGNN 余弦打分 + CSR 分段 softmax + 加权聚合 | 纳入 |
| [`csr_appnp_propagate_fused`](../../graph/csr_appnp_propagate_fused/README.md) | 定步数传播阶段乒乓 workspace 融合 | 暂缓 |
| [`csr_arma_stack_propagate_fused`](../../graph/csr_arma_stack_propagate_fused/README.md) | K 路并行栈式加权传播 + root/bias + ReLU | 纳入 |
| [`csr_chebyshev_basis_k3_fused`](../../graph/csr_chebyshev_basis_k3_fused/README.md) | ChebConv 的三阶 Chebyshev 基特征生成 | 纳入 |
| [`csr_film_modulated_mean_fused`](../../graph/csr_film_modulated_mean_fused/README.md) | FiLM 特征调制、可选 ReLU 和 CSR 邻居均值聚合 | 纳入 |
| [`csr_gat_attention_aggregate_fused`](../../graph/csr_gat_attention_aggregate_fused/README.md) | GAT 稀疏注意力打分、CSR 分段归一化和邻居聚合 | 纳入 |
| [`csr_gatv2_dynamic_attention_aggregate_fused`](../../graph/csr_gatv2_dynamic_attention_aggregate_fused/README.md) | GATv2 动态注意力打分、CSR 分段归一化和邻居聚合 | 纳入 |
| [`csr_gcn2_residual_propagate_fused`](../../graph/csr_gcn2_residual_propagate_fused/README.md) | 传播 + 初始残差融合 | 纳入 |
| [`csr_genconv_softmax_aggregate_fused`](../../graph/csr_genconv_softmax_aggregate_fused/README.md) | GENConv + SoftmaxAggregation 的消息与聚合融合 | 纳入 |
| [`csr_hypergraph_attention_two_stage_propagate_fused`](../../graph/csr_hypergraph_attention_two_stage_propagate_fused/README.md) | 节点-超边-节点两阶段注意力传播 | 纳入 |
| [`csr_lightgcn_k2_weighted_sum_fused`](../../graph/csr_lightgcn_k2_weighted_sum_fused/README.md) | K=2 对称归一化两跳传播 + 层加权求和 | 纳入 |
| [`csr_point_transformer_attention_aggregate_fused`](../../graph/csr_point_transformer_attention_aggregate_fused/README.md) | 点云 CSR 图上的位置注意力 + 分段 softmax + 位置增量聚合 | 纳入 |
| [`csr_sage_mean_root_relu_fused`](../../graph/csr_sage_mean_root_relu_fused/README.md) | 邻居均值 + root 分支 + ReLU 融合 | 纳入 |
| [`csr_signed_cross_mean_pack_fused`](../../graph/csr_signed_cross_mean_pack_fused/README.md) | 第二层正/负邻域交叉均值打包 | 纳入 |
| [`csr_supergat_dot_attention_aggregate_fused`](../../graph/csr_supergat_dot_attention_aggregate_fused/README.md) | SuperGAT-SD 缩放点积注意力消息阶段融合 | 纳入 |
| [`csr_tagcn_basis_k3_fused`](../../graph/csr_tagcn_basis_k3_fused/README.md) | `K=3` 四阶特征基逐级传播 | 纳入 |
| [`csr_transformer_dot_attention_aggregate_fused`](../../graph/csr_transformer_dot_attention_aggregate_fused/README.md) | 缩放点积多头注意力 + CSR softmax + 聚合 | 纳入 |
| [`edgepool_sorted_rank_contract_fused`](../../graph/edgepool_sorted_rank_contract_fused/README.md) | PyG EdgePooling 的贪心端点匹配与簇 ID 生成 | 暂缓 |
| [`sort_aggregation_topk_fused`](../../graph/sort_aggregation_topk_fused/README.md) | DGCNN SortAggregation 的稳定排序 + TopK + 零填充 | 纳入 |

## 几何计算（geometry）

| 算子 | 功能 | 常规构建 |
| --- | --- | --- |
| [`dimenet_triplet_angle_fused`](../../geometry/dimenet_triplet_angle_fused/README.md) | 三元组角度 `atan2` 几何计算 | 纳入 |
| [`dimenet_triplet_enumerate_fused`](../../geometry/dimenet_triplet_enumerate_fused/README.md) | 方向性 `k→j→i` 三元组枚举 | 纳入 |
| [`farthest_point_sampling_fused`](../../geometry/farthest_point_sampling_fused/README.md) | 点云最远点采样（FPS）中心点选取 | 纳入 |
| [`gemnet_quadruplet_geometry_fused`](../../geometry/gemnet_quadruplet_geometry_fused/README.md) | 官方 GemNet 四元组几何（角度与投影扭转角） | 暂缓 |
| [`point_ball_query_fused`](../../geometry/point_ball_query_fused/README.md) | 球半径邻域查询 + 距离过滤 + 有效计数 | 纳入 |
| [`ppf_point_pair_features_fused`](../../geometry/ppf_point_pair_features_fused/README.md) | 点对特征（距离 + 三个法向角）计算 | 纳入 |

## PID 整定（pid）

| 算子 | 功能 | 常规构建 |
| --- | --- | --- |
| [`pid_control_performance_metrics`](../../pid/pid_control_performance_metrics/README.md) | 控制性能指标（IAE/ISE/ITAE 等） | 纳入 |
| [`pid_fopdt_basis_gemm_fit`](../../pid/pid_fopdt_basis_gemm_fit/README.md) | FOPDT 模型辨识（basis-GEMM 加速） | 纳入 |
| [`pid_fopdt_batch_rollout_score`](../../pid/pid_fopdt_batch_rollout_score/README.md) | FOPDT 候选闭环仿真 + 评分 + best 选择 | 纳入 |
| [`pid_ipdt_basis_gemm_fit`](../../pid/pid_ipdt_basis_gemm_fit/README.md) | IPDT 模型辨识（basis-GEMM 加速） | 纳入 |
| [`pid_ipdt_batch_rollout_score`](../../pid/pid_ipdt_batch_rollout_score/README.md) | IPDT 候选闭环仿真 + 评分 + best 选择 | 纳入 |
| [`pid_process_capability_metrics`](../../pid/pid_process_capability_metrics/README.md) | 过程能力指数（Cp/Cpk 等） | 纳入 |
| [`pid_residual_diagnostics`](../../pid/pid_residual_diagnostics/README.md) | 残差诊断 | 纳入 |
| [`pid_sopdt_basis_gemm_fit`](../../pid/pid_sopdt_basis_gemm_fit/README.md) | SOPDT 模型辨识（basis-GEMM 加速） | 纳入 |
| [`pid_sopdt_batch_rollout_score`](../../pid/pid_sopdt_batch_rollout_score/README.md) | SOPDT 候选闭环仿真 + 评分 + best 选择 | 纳入 |
| [`pid_step_response_features`](../../pid/pid_step_response_features/README.md) | 阶跃响应特征提取（上升时间/超调/稳态误差等） | 纳入 |
| [`pid_tuning_rule_batch`](../../pid/pid_tuning_rule_batch/README.md) | 批量整定规则（Ziegler-Nichols / IMC / Cohen-Coon） | 纳入 |
| [`pid_windowed_residual_diagnostics`](../../pid/pid_windowed_residual_diagnostics/README.md) | 窗口残差诊断 | 纳入 |

## 时序预测（time_series）

| 算子 | 功能 | 常规构建 |
| --- | --- | --- |
| [`anomaly_association_discrepancy_kl_fused`](../../time_series/anomaly_association_discrepancy_kl_fused/README.md) | Anomaly Transformer prior/series 对称 KL 差异融合 | 暂缓 |
| [`autocorr_fused_aggregate`](../../time_series/autocorr_fused_aggregate/README.md) | 自相关筛选 + lag 权重 + 时移聚合 | 暂缓 |
| [`autoformer_inference_aggregate_fused`](../../time_series/autoformer_inference_aggregate_fused/README.md) | 均值归约 + TopK + softmax + 循环移位加权聚合融合 | 暂缓 |
| [`batch_spd_inv_fp32`](../../time_series/batch_spd_inv_fp32/README.md) | 批量 SPD 矩阵求逆，替换 `torch.linalg.lstsq` CPU fallback | 暂缓 |
| [`batched_kalman_filter_rollout_fused`](../../time_series/batched_kalman_filter_rollout_fused/README.md) | 批量卡尔曼滤波滚动递推与协方差更新融合 | 纳入 |
| [`cfc_scan_fused`](../../time_series/cfc_scan_fused/README.md) | CfC 递归扫描融合 | 暂缓 |
| [`cornn_scan_fused`](../../time_series/cornn_scan_fused/README.md) | coRNN 递归扫描融合 | 暂缓 |
| [`cusum_alarm_batch_fused`](../../time_series/cusum_alarm_batch_fused/README.md) | 批量双侧 CUSUM 漂移检测与报警状态机融合 | 纳入 |
| [`ets_holt_winters_damped_scan_fused`](../../time_series/ets_holt_winters_damped_scan_fused/README.md) | 阻尼加法 Holt-Winters 季节滤波、多步预测与创新误差平方和 | 纳入 |
| [`fused_kan_spline_basis_linear`](../../time_series/fused_kan_spline_basis_linear/README.md) | TimeKAN 三阶 Cox-de Boor B 样条基 + SiLU 残差收缩融合 | 暂缓 |
| [`fused_revin_patch_unfold_linear`](../../time_series/fused_revin_patch_unfold_linear/README.md) | RevIN 归一化 + patch unfold + 线性投影融合 | 暂缓 |
| [`fused_rfft_spectral_filter`](../../time_series/fused_rfft_spectral_filter/README.md) | 实序列 FFT + 频域谱滤波 + IFFT 融合 | 纳入 |
| [`gated_deltanet_chunk_scan_fused`](../../time_series/gated_deltanet_chunk_scan_fused/README.md) | Gated DeltaNet 分块扫描，融合门控遗忘与基于预测误差的状态更新 | 纳入 |
| [`gaussian_mixture_crps_grad_fused`](../../time_series/gaussian_mixture_crps_grad_fused/README.md) | 高斯混合分布的连续排名概率评分（CRPS）及权重、均值、标准差梯度 | 纳入 |
| [`hierarchical_forecast_mint_reconcile_fused`](../../time_series/hierarchical_forecast_mint_reconcile_fused/README.md) | 分层预测的 WLS/MinT 一致性校正与非负投影 | 纳入 |
| [`kairos_dynamic_patch_split_fused`](../../time_series/kairos_dynamic_patch_split_fused/README.md) | Kairos 动态拆分序列片段，同步整理掩码、片段长度与专家路由信息 | 纳入 |
| [`kairos_patch_metadata_expand_fused`](../../time_series/kairos_patch_metadata_expand_fused/README.md) | Kairos 多粒度片段的父块索引、时间区间及路由层级展开 | 纳入 |
| [`ltc_scan_fused`](../../time_series/ltc_scan_fused/README.md) | LTC 递归扫描融合 | 暂缓 |
| [`mamba2_ssd_chunk_scan`](../../time_series/mamba2_ssd_chunk_scan/README.md) | Mamba-2 SSD 分块扫描的四阶段 Cube-Vector 融合 | 暂缓 |
| [`mamba2_ssd_chunk_scan_grad`](../../time_series/mamba2_ssd_chunk_scan_grad/README.md) | Mamba-2 SSD 分块扫描的反向梯度融合 | 暂缓 |
| [`mlstm_chunkwise_matrix_memory`](../../time_series/mlstm_chunkwise_matrix_memory/README.md) | mLSTM 分块矩阵记忆（chunkwise matrix memory）融合 | 暂缓 |
| [`moirai2_partial_rotary_qk_fused`](../../time_series/moirai2_partial_rotary_qk_fused/README.md) | Moirai 2.0 注意力 Q/K 联合部分旋转位置编码（RoPE） | 纳入 |
| [`mpc_box_projected_rollout_fused`](../../time_series/mpc_box_projected_rollout_fused/README.md) | 盒约束投影梯度 MPC 滚动优化融合 | 纳入 |
| [`quantile_huber_monotonic_rearrange_grad_fused`](../../time_series/quantile_huber_monotonic_rearrange_grad_fused/README.md) | 分位数单调重排、Quantile-Huber 损失与逆置换梯度回传 | 纳入 |
| [`reformer_lsh_bucket_sort`](../../time_series/reformer_lsh_bucket_sort/README.md) | LSH 分桶排序 + sticker/inverse 构造融合 | 纳入 |
| [`reformer_lsh_qkv_gather`](../../time_series/reformer_lsh_qkv_gather/README.md) | 复用 LSH index 整理 query/key 与 value | 暂缓 |
| [`s6scan_fused`](../../time_series/s6scan_fused/README.md) | S6 扫描 + softplus + 累积融合 | 暂缓 |
| [`selective_scan_1d`](../../time_series/selective_scan_1d/README.md) | 时间维选择性扫描融合 | 纳入 |
| [`sru_scan_fused`](../../time_series/sru_scan_fused/README.md) | SRU 递归扫描融合 | 暂缓 |
| [`theta_ses_drift_scan_fused`](../../time_series/theta_ses_drift_scan_fused/README.md) | 阻尼 Theta / 带漂移的简单指数平滑（SES）递推、样本内均方误差与多步预测 | 纳入 |
| [`timesnet2d_period_fold_aggregate`](../../time_series/timesnet2d_period_fold_aggregate/README.md) | TimesNet 二维多周期折叠 + stencil 滤波 + softmax 幅度聚合 | 暂缓 |
| [`tirex_slstm_cell`](../../time_series/tirex_slstm_cell/README.md) | sLSTM 门控 + 稳定化 + 状态更新融合 | 暂缓 |
| [`toto2_quantile_sort9_fused`](../../time_series/toto2_quantile_sort9_fused/README.md) | 九分位无分支排序网络融合 | 纳入 |
| [`unicornn_scan_fused`](../../time_series/unicornn_scan_fused/README.md) | UnICORNN 递归扫描融合 | 暂缓 |

## Python 项目

Python 项目在 `MATCHEM_PYTHON_OPERATORS` 中单独登记，可用 `bash build.sh --python <路径>` 运行。

- [DAO](../../experimental/dao/) 面向材料性质预测，依赖配套的 PyPTO 和 CANN 环境。
- [SmallData](../../experimental/small_data/README.md) 提供基于 PyTorch 的高斯过程回归和贝叶斯优化。
- [MatRCA](../../experimental/matrca/README.md) 提供面向材料研发与生产的根因分析（SHAP 归因、PC 因果发现与约束反事实）PyTorch 参考实现。
