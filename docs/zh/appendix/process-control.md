# 工业生产：控制、质量与运行

本页面向化工、能源、材料与离散制造中的生产环节，聚焦模型辨识、控制器整定、在线预测、质量与设备健康、运行优化等任务。

> 仓库已按能力将原 `prediction/ProcessControl/` 拆为四个一级算子族：
> `pid/`、`time_series/`、`graph/`、`geometry/`。本页保留**生产域**的场景视角；
> 研发域（设计、仿真、试制）见 [dir_structure.md](dir_structure.md) 与 [roadmap.md](../../../roadmap.md)。

## 已落地算子族

| 方向 | 算子族 | 阶段 | 状态 | 说明 |
|------|--------|------|------|------|
| PID 模型辨识与整定 | [pid/](../../../pid/README.md) | 生产 | ✅ Ascend C | FOPDT/IPDT/SOPDT 多回路多候选辨识、诊断、整定、闭环选优与评估（12 个算子目录） |
| 时序预测、监测与控制 | [time_series/](../../../time_series/README.md) | 生产 | ✅ Ascend C | 扫描与频域处理、动态分块、概率预测、分层协调、状态估计与控制（34 个目录，16 个纳入常规构建） |
| 图学习 | [graph/](../../../graph/README.md) | 研发 | ✅ Ascend C | CSR 图传播、图注意力、图池化（20 个算子目录）；生产侧可用于质量与设备数据的图表征 |
| 点云与分子几何 | [geometry/](../../../geometry/README.md) | 研发 | ✅ Ascend C | 点云邻域/采样、点对特征、DimeNet/GemNet 多体几何（6 个算子目录） |

> ✅ Ascend C 仅表明目录已入库，不代表完成装包或实机验证。常规构建与暂缓状态见 [op_list.md](../op_list.md)。

## 按生产任务选算子

| 任务 | 示例 | 使用边界 |
|---|---|---|
| 状态估计与偏移告警 | [批量 Kalman 滤波](../../../time_series/batched_kalman_filter_rollout_fused/README.md)、[双侧 CUSUM](../../../time_series/cusum_alarm_batch_fused/README.md) | CUSUM 每次调用从零累积，跨窗口状态需另行处理 |
| 预测与层级一致性 | [阻尼 Holt-Winters](../../../time_series/ets_holt_winters_damped_scan_fused/README.md)、[MinT 协调](../../../time_series/hierarchical_forecast_mint_reconcile_fused/README.md) | 区分单序列预测与多层级预测结果的协调 |
| 有界控制候选评估 | [盒约束 MPC](../../../time_series/mpc_box_projected_rollout_fused/README.md) | 固定迭代的近似求解，不保证收敛或硬实时；实验性直调接口不是标准两阶段 ACLNN |

## 生产域规划方向

| 方向 | 典型任务 | 状态 |
|------|----------|------|
| 质量与检测 | 表面缺陷、尺寸与形位、装配完整性、在线成分/光谱 | 规划中 |
| 设备健康与运维 | 振动/电流特征、剩余寿命、异常工况、故障根因（`experimental/matrca/` 提供材料/工艺根因分析 PyTorch 参考实现） | 已有状态估计与告警算子，完整诊断流程仍需上层集成 |
| 生产运行优化 | 排产调度、能耗与公用工程、物料平衡、多目标工艺参数 | 规划中 |

> 规划项只有在存在稳定的 kernel 级热点时才进本仓；纯编排、纯优化类能力留在上层应用。

## 典型场景

- 批量回路整定：一次性对装置中多条温度、压力、流量、液位回路进行候选模型筛选。
- 在线自整定：滚动窗口数据到达后，快速刷新过程模型参数，为 PID 参数整定提供基础。
- 仿真平台评估：在工艺仿真、数字孪生或控制策略搜索中，对大量候选参数进行批量打分。
- 在线时序预测：用融合算子处理 torch_npu/PyTorch 难以高效实现的扫描、自相关和 LSH 分桶子图。
- 质量与设备信号：在单个 kernel 中提取振动、电流、光谱等高频序列的特征，供检测与诊断模型使用。
