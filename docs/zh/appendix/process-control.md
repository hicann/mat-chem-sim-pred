# 工业生产：控制、质量与运行

本页面向化工、能源、材料与离散制造中的生产环节，聚焦模型辨识、控制器整定、在线预测、质量与设备健康、运行优化等任务。

> 仓库已按能力将原 `prediction/ProcessControl/` 拆为四个一级算子族：
> `pid/`、`time_series/`、`graph/`、`geometry/`。本页保留**生产域**的场景视角；
> 研发域（设计、仿真、试制）见 [dir_structure.md](dir_structure.md) 与 [roadmap.md](../../../roadmap.md)。

## 已落地算子族

| 方向 | 算子族 | 阶段 | 状态 | 说明 |
|------|--------|------|------|------|
| PID 模型辨识与整定 | [pid/](../../../pid/README.md) | 生产 | ✅ Ascend C | FOPDT/IPDT/SOPDT 多回路多候选辨识、诊断、整定、闭环选优与评估（12 个算子目录） |
| 生产时序预测 | [time_series/](../../../time_series/README.md) | 生产 | ✅ Ascend C | SSM/Mamba 扫描、Autoformer/Reformer 聚合、TimesNet/KAN/RFFT 与连续时间 RNN 融合（21 个算子目录） |
| 图学习 | [graph/](../../../graph/README.md) | 研发 | ✅ Ascend C | CSR 图传播、图注意力、图池化（20 个算子目录）；生产侧可用于质量与设备数据的图表征 |
| 点云与分子几何 | [geometry/](../../../geometry/README.md) | 研发 | ✅ Ascend C | 点云邻域/采样、点对特征、DimeNet/GemNet 多体几何（6 个算子目录） |

> ✅ Ascend C = 已入库 Ascend C 算子；常规构建范围与暂缓状态以 [op_list.md](../op_list.md) 为准。

## 生产域规划方向

| 方向 | 典型任务 | 状态 |
|------|----------|------|
| 质量与检测 | 表面缺陷、尺寸与形位、装配完整性、在线成分/光谱 | 规划中 |
| 设备健康与运维 | 振动/电流特征、剩余寿命、异常工况、故障根因（`experimental/matrca/` 提供材料/工艺根因分析 PyTorch 参考实现） | 部分参考实现 / 规划中 |
| 生产运行优化 | 排产调度、能耗与公用工程、物料平衡、多目标工艺参数 | 规划中 |

> 规划项只有在存在稳定的 kernel 级热点时才进本仓；纯编排、纯优化类能力留在上层应用。

## 典型场景

- 批量回路整定：一次性对装置中多条温度、压力、流量、液位回路进行候选模型筛选。
- 在线自整定：滚动窗口数据到达后，快速刷新过程模型参数，为 PID 参数整定提供基础。
- 仿真平台评估：在工艺仿真、数字孪生或控制策略搜索中，对大量候选参数进行批量打分。
- 在线时序预测：为 torch_npu/PyTorch 路径中无法高效表达的 scan、autocorrelation 和 LSH 分桶子图提供 fused operator。
- 质量与设备信号：把振动、电流、光谱等高频序列的特征计算下沉为单 kernel，供上层检测与诊断模型调用。
