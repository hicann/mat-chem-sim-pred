# Tutorial / 教程

从教程 00 检查环境，再按兴趣选择 Ascend C 算子开发或建模示例。各教程均使用 Jupyter Notebook。

## 适用人群

- 希望了解 **CANN Ascend C** 算子开发的初学者
- 对 **化工 + AI** 交叉领域感兴趣的研究人员和工程师
- 希望将 **分子模拟 / PDE 求解 / 表格预测 / 时序建模 / 小数据优化** 迁移到昇腾 NPU 的开发者

## 教程目录

| 编号 | 名称 | 内容 | 运行条件与限制 |
|------|------|------|----------|
| 00 | **环境准备** | 检查 Python 依赖、目录和 PyTorch 矩阵乘法 | 已克隆仓库 |
| 01 | **Ascend C 基础** | 算子结构、模板解读、构建流程 | 教程 00 |
| 02 | **材料性质预测** | 硅晶体结构和距离直方图；可选检查 DAO 导入 | 教程 01 |
| 03 | **机器学习分子动力学** | PyTorch 演示 LJ 力场与时间积分 | 教程 01 |
| 04 | **AI for PDE** | PINN/FNO/DeepONet 原理、PyTorch PINN 示例 | 教程 01 |
| 05 | **表格类数据预测** | TabNet 特征选择原理与合成数据 | 模型代码仅供阅读 |
| 06 | **时序类数据预测** | TimesNet 周期发现原理与合成数据 | 模型代码仅供阅读 |
| 07 | **小数据预测与优化** | 高斯过程回归、贝叶斯优化实战 | 教程 00 |

## 使用方式

### 方式一：本地 Jupyter

```bash
# 在仓库根目录安装基础依赖
python -m pip install jupyter torch numpy matplotlib

# 启动
cd tutorial
jupyter notebook
```

### 方式二：华为开发者空间 AI NoteBook

1. 登录 [华为开发者空间](https://developer.huaweicloud.com/space)
2. 创建 Notebook 实例，选择 `Ascend-Powered-Engine` 镜像
3. 克隆本仓库后进入 `tutorial/` 目录
4. 打开对应 `.ipynb` 文件运行

## 学习路径推荐

```
初学者 ──→ 00 环境准备
           │
           ├──→ 01 Ascend C 基础 ──→ 02 材料预测 / 03 AI4MD / 04 AI4PDE
           │
           └──→ 05 表格预测 / 06 时序预测 / 07 小数据优化
```

## 运行范围

- 内核工作目录应为 `tutorial/`。教程 02 的 DAO 导入依赖匹配的 PyPTO 与 CANN；没有该环境可跳过导入单元。
- 教程 03、04 不启动 NPU kernel。涉及的 LJ、Velocity Verlet、PINN、FNO、DeepONet 等目录当前在 [暂缓构建清单](../cmake/variables.cmake) 中。
- 教程 05、06 使用的旧版 TabNet 和 TimesNet 模块不在本仓库中。请只运行合成数据单元。
- 教程 07 对应 [小数据参考实现](../experimental/small_data/README.md)。验证当前接口可在仓库根目录执行 `python -m pytest experimental/small_data/test_gpr.py -q`（需 pytest）。
