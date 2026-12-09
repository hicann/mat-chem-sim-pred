# MatRCA — 材料性能根因分析（PyTorch 参考实现）

## 领域简介

材料研发和生产中经常出现批次性能偏差：胎面胶拉伸强度偏低、铝合金屈服强度不达标、复合材料层间剪切强度波动。工艺工程师需要回答三个问题：

1. **哪些配方或工艺因素**导致了这次偏差；
2. 这些因素之间、以及它们和目标性能之间的**因果关系**是什么；
3. **改哪几个参数、改多少**，才能把性能拉回目标，同时不违反工艺边界和配方约束。

MatRCA 用 **归因 → 因果发现 → 因果干预** 三层流程回答这三个问题。三层中计算最密集的部分（置换 SHAP 联盟评估、PC 算法的 Fisher-Z 条件独立性检验、反事实配方优化）都写成 PyTorch 批量张量运算，可以通过 `torch_npu` 在昇腾 NPU 上执行，也可以作为后续 Ascend C 迁移的参考。

- **服务阶段**：研发（配方/工艺设计诊断）与生产（质量异常追溯）。
- **不在本目录范围**：在线控制与 PID 整定（见 `pid/`）、时序异常检测（见 `time_series/`）、Ascend C kernel 实现。

框架本身不包含任何特定材料的知识。材料体系通过 **领域包（YAML）** 描述，目录内自带三个示例：

| 领域包 | 材料体系 | 目标性能 |
|---|---|---|
| `domains/rubber_ssbr_silica.yaml` | SSBR/白炭黑胎面胶（20 个配料和聚合物参数） | 拉伸强度，越高越好 |
| `domains/aluminium_7xxx.yaml` | 7xxx 系 Al-Zn-Mg-Cu 合金（成分 + 热处理） | 屈服强度，越高越好 |
| `domains/epoxy_cfrp.yaml` | 碳纤维/环氧层合板（材料 → 固化工艺 → 孔隙率） | 层间剪切强度 ILSS，越高越好 |

> **数据说明：本目录所有示例和测试数据均为合成数据。** 训练数据由 `matrca/datasets.py` 按人为设定的机理公式加随机噪声生成（固定 seed），`examples/history_rubber_synthetic.csv` 是人为构造的历史验证记录。不包含任何真实实验或生产数据。

## 方法

```
材料数据 (CSV) + 领域包 (YAML)
        │
数据质量校验：越界、常数列、强共线、稀有类别、约束违例、样本量、离群值
        │
可微代理模型 (MLP / FT-Transformer)                       ← 张量计算：训练与前向
        │
Layer 1  批量置换 SHAP：样本 × 排列 × 联盟一次性构造批量前向    ← 张量计算
         Bootstrap 稳定性 CV、Friedman H² 交互筛查
        │  SHAP 排名前 N 的连续变量
Layer 2  稳定 PC 算法：同一层的全部 Fisher-Z 检验              ← 张量计算：[T, k, k] 批量求逆
         + 领域先验（层级顺序、必有边、禁止边）+ Meek 规则
        │  与目标有因果路径的变量
Layer 3  后门 ATE + 安慰剂反驳（DoWhy，可选）；DML CATE（EconML，可选）
         梯度反事实：多起点并行 Adam 求最小改动配方             ← 张量计算：批量梯度优化
         满足工艺边界、比例约束、成分和为 100（余量元素）
        │
综合置信度 = 0.30×稳定性 + 0.25×偏离度 + 0.25×因果一致性 + 0.20×历史验证率
```

| 模块 | 实现 | 独立正确性基准 | 断言 |
|---|---|---|---|
| SHAP | `matrca/explain.py` | 线性模型解析解；`shap.PermutationExplainer`（可选） | 解析解误差 < 1e-5；与 shap 的 Pearson r ≥ 0.9999 |
| 因果发现 | `matrca/causal_discovery.py` | `causal-learn` PC（fisherz, stable, uc_rule=0, uc_priority=2，可选） | 骨架与边方向完全一致 |
| 反事实 | `matrca/counterfactual.py` | 约束解析检查 | 预测值达到目标，成分和/比例约束在容差内 |
| 设备一致性 | `tests/test_device_consistency.py` | float64 CPU 结果 | float32 与 float64 的 PC 结构一致；分块大小不影响结果 |

## 目录结构

```
experimental/matrca/
├── README.md
├── run_rca.py               主入口
├── infer.py                 加载 model.pt 做在线推理
├── bench.py                 张量实现 vs CPU 参考库 的耗时与一致性对比
├── requirements.txt         核心依赖
├── requirements-causal.txt  可选：DoWhy / EconML
├── requirements-bench.txt   可选：shap / causal-learn / dice-ml（对照基准）
├── configs/default.yaml     分析预算与模型设置
├── domains/                 材料领域包
├── examples/                合成历史验证记录
├── matrca/                  核心实现（domain / data / validation / model / explain /
│                            causal_discovery / counterfactual / effects / layers / report / pipeline）
└── tests/                   pytest：单元、正确性对照、设备一致性、端到端
```

## 输入与输出

**输入**：领域包 YAML（特征、单位、因果层级、工艺边界、专家先验边、配方约束）+ 数据 CSV（不提供时使用合成数据）+ 可选的历史验证 CSV（列 `feature, validated`）。

**输出**（默认写到 `output/`）：

| 文件 | 内容 |
|---|---|
| `data_quality.csv` | 数据质量检查（存在 error 时默认停止，可用 `--allow-quality-errors` 继续） |
| `report.md` / `report.html` / `report.json` | 单页汇总报告 |
| `model.pt` | 代理模型 |
| `shap_values` / `shap_importance` / `shap_stability` / `interactions.csv` | Layer 1 |
| `causal_adjacency` / `causal_edges.csv` | Layer 2，每条边注明来源（PC、层级定向、专家先验） |
| `ate_results` / `cate_result.csv` | Layer 3 效应、置信区间、安慰剂反驳 |
| `counterfactuals.csv` | 满足目标和约束的最小改动方案 |
| `rca_result.csv` | 最终根因排名与综合置信度 |
| `run_summary.json` | 模型指标、设备、各阶段耗时、完整配置 |

命令行退出码：0 成功，1 缺少输出，2 领域包有误，3 数据质量检查未通过。

## 环境与运行

```bash
cd experimental/matrca
pip install -r requirements.txt            # 核心依赖
pip install -r requirements-causal.txt     # 可选：DoWhy 后门 ATE、EconML CATE（未安装时 ATE 退回 OLS，CATE 跳过）

python run_rca.py --domain domains/rubber_ssbr_silica.yaml
python run_rca.py --domain domains/aluminium_7xxx.yaml --arch ft_transformer
python run_rca.py --domain domains/epoxy_cfrp.yaml --report-format md,html
python run_rca.py --domain my_material.yaml --data my_data.csv --history my_history.csv
```

**昇腾 NPU**：按 [Ascend Extension for PyTorch](https://gitcode.com/Ascend/pytorch) 的版本配套表安装与 CANN 匹配的 `torch` 和 `torch_npu`，`source /usr/local/Ascend/ascend-toolkit/set_env.sh` 后加 `--device npu` 运行。`--device auto`（默认）按 NPU → CUDA → CPU 选择设备，也可用环境变量 `RCA_DEVICE` 指定。NPU 上统计计算使用 float32，CPU/GPU 上使用 float64；`linalg.inv`、`erfc` 在当前软件栈不可用时会自动退回 CPU 执行该算子并给出提示。

## 测试

```bash
# 仓库统一入口
bash build.sh --python experimental/matrca

# 或直接运行
cd experimental/matrca && python -m pytest tests -v
```
## 性能

**阶段：新增功能（首次适配）。**

| 任务 | 规模 | MatRCA | CPU 参考库 | 比值 | 一致性 |
|---|---|---|---|---|---|
| SHAP，橡胶 | 3 样本 × 128 排列，20 特征，64.5 万次前向 | 0.182 s | shap 0.251 s | 1.4× | r = 0.999999，Top-5 相同 |
| SHAP，铝合金 | 3 样本 × 128 排列，11 特征 | 0.093 s | shap 0.176 s | 1.9× | r = 0.999986，Top-5 相同 |
| PC，随机 DAG | p=30，n=5000，16,556 次检验 | 0.016 s | causal-learn 0.802 s | 50.5× | 骨架和方向完全一致 |
| PC，随机 DAG | p=50，n=5000，32,324 次检验 | 0.036 s | causal-learn 1.844 s | 50.9× | 骨架和方向完全一致 |
| 反事实，橡胶 | 5 个异常样本 | 1.782 s | DiCE 0.517 s | 0.3× | 都解出 5/5；平均 L1 1.98 vs 2.42 |
| 反事实，铝合金（含成分和约束） | 5 个异常样本 | 2.038 s | DiCE 0.559 s | 0.3× | 5/5 满足约束 vs DiCE 0/5 |

反事实优化是 300 步顺序迭代、每步批量较小，所以比 DiCE 慢，但能处理 DiCE 处理不了的配方约束。以上为一次 bench 运行的结果，未做多次运行取均值。

## 限制

- 内置数据均为合成数据，只用于演示和测试，不代表任何真实材料体系的定量规律。
- 样本量较小（几百条）时，PC 结构和 SHAP 中尾部排序会有波动，请结合 `shap_stability.csv` 和专家先验解读。
- 反事实优化时中介变量保持当前值不变，给出的是直接效应方向上的调整方案。
- 本目录是 PyTorch 参考实现，尚无 Ascend C kernel。批量 Fisher-Z 子矩阵求逆和批量置换前向是后续迁移的候选热点。

分析结果仅供研发和工艺人员参考，不能替代实验验证。
