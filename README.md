<div align="center">

# mat-chem-sim-pred

[![license](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![docs](https://img.shields.io/badge/docs-docs%2Fzh-green.svg)](docs/zh/README.md)
[![contributing](https://img.shields.io/badge/contributing-CONTRIBUTING-teal.svg)](CONTRIBUTING.md)

</div>

---

## 概述

mat-chem-sim-pred 是基于 [CANN](https://www.hiascend.com/software/cann) 的工业制造算子库。算子按计算任务分为六类：分子模拟、连续介质仿真、图学习、几何计算、PID 整定和时序预测。

[算子清单](docs/zh/op_list.md) · [安装说明](docs/zh/install/quick_install.md) · [快速开始](#快速开始) · [贡献指南](CONTRIBUTING.md)

新增或恢复算子前，请先核对[新增算子准入](CONTRIBUTING.md#新增算子准入)。常规构建、产包、安装和设备数值验证须分别报告。

## 最新动态

- [2026/12] [时序预测](time_series/README.md) 新增 9 个算子，覆盖 Holt-Winters 与 Theta 预测、Gated DeltaNet、Kairos 动态分片、Moirai 2.0 位置编码、分层预测校正和概率预测损失梯度。
- [2026/12] [分子模拟](md/README.md) 新增 7 个 MACE 算子，用于周期性近邻搜索、等变张量积、消息聚合和对称收缩。[性能报告](md/benchmark.md)记录了各算子的输入规模和计时范围。
- [2026/12] [分子模拟](md/README.md) 新增 5 个 MatterGen/GemNet 算子，覆盖对称边重排、边关系与保序三元组构造和 ragged-dense 位拷贝。[基本测量](md/mattergen_benchmark.md)记录了合成输入、计时口径和实测结果。
- [2026/12] 新增 [MatRCA](experimental/matrca/README.md)，提供材料性能根因分析的 PyTorch 参考实现。
- [2026/12] 六个算子族迁至仓库根目录，支持通过[手动流水线](docs/zh/appendix/operator_package.md)打包、安装和验证自定义算子。

## 适用范围

本仓库提供工业模型中的计算组件，不包含完整的训练框架、工艺包或产线控制系统。例如，MACE 近邻算子负责生成周期边，模型仍需准备晶胞和坐标；PID 算子可以对候选参数评分，实际控制回路由应用管理。

集成前，请核对算子 README 中的输入布局、工作区和硬件要求。一个公开接口可能按顺序启动多个内核。各行业应用场景和后续计划见[路线图](roadmap.md)。

## 能力矩阵

下表按目录统计。常规构建列表示 `bash build.sh --list` 列出的算子数。打包结果和实机测试记录请查阅各算子文档。

| 能力族 | 目录 | 阶段 | 算子目录数 | 常规构建 | 服务场景 |
|---|---|---|---:|---:|---|
| 分子与材料模拟（AI4MD） | [`md/`](md/README.md) | 研发 | 19 | 12 | MACE 近邻、张量积、消息聚合与对称收缩；MatterGen/GemNet 图构造和 ragged-dense 位拷贝；经典力场、约束、积分、DPD 和 DeepMD 逐元素计算暂缓构建 |
| 连续介质仿真（AI4PDE） | [`pde/`](pde/README.md) | 研发 | 3 | 0 | PINN / FNO / DeepONet 推理；结构、流体、传热仿真代理的基础 |
| 图学习（graph） | [`graph/`](graph/README.md) | 研发 | 20 | 18 | CSR 图传播、图注意力、图池化；可复用于分子图、社交图、CAD 装配图 |
| 点云与分子几何（geometry） | [`geometry/`](geometry/README.md) | 研发 | 6 | 5 | 点云邻域/采样、点对特征、DimeNet/GemNet 多体几何；可复用于 CAD / 扫描表征 |
| PID 整定全流程（PIDModelFit） | [`pid/`](pid/README.md) | 生产 | 12 | 12 | 模型辨识 → 诊断 → 整定 → 仿真选优 → 评估 |
| 生产时序预测（TimeSeriesForecast） | [`time_series/`](time_series/README.md) | 生产 | 34 | 16 | 时序扫描、统计预测、概率损失梯度、分层预测校正、卡尔曼滤波、CUSUM 报警与 MPC 滚动优化 |
| **合计** | | | **94** | **63** | **31 个暂缓构建**，见 [构建配置](cmake/variables.cmake) 中的 `MATCHEM_SKIP_OPERATORS` |

三个 Python 参考项目单独统计：[DAO](experimental/dao/) 用于材料性质预测，[SmallData](experimental/small_data/README.md) 提供高斯过程回归和贝叶斯优化，[MatRCA](experimental/matrca/README.md) 用于分析材料性能偏差的原因。

## 仓库结构

```text
mat-chem-sim-pred/
├── cmake/                  # 构建配置与算子族单一配置源（variables.cmake）
├── common/                 # 跨算子公共层（inc / src / tests 与 Python 公共模块）
├── md/                     # 分子与材料模拟，含 MACE/MatterGen 公共实现和性能报告
├── pde/                    # 连续介质仿真与 pde_common
├── graph/                  # 图学习
├── geometry/               # 点云与分子几何
├── pid/                    # PID 整定与端到端验证
├── time_series/            # 生产时序、滤波、预测与控制
├── docs/standards/         # 算子单元标准
├── docs/zh/                # 文档中心：快速入门、算子清单、目录与治理说明
├── examples/               # 跨算子示例（当前仅占位）
├── experimental/           # 试验区与 Python 参考实现（dao / small_data / matrca）
├── scripts/                # build.sh 与 OPP 打包/校验的实现
├── tests/ut/               # 全仓目录契约、打包契约与参考策略测试（无需 CANN/NPU）
├── template/               # 算子文档与代码模板
├── tutorial/               # 教程 notebook
├── CMakeLists.txt          # 顶层入口：公共层 + 算子聚合
├── build.sh                # 统一构建入口
└── .gitcode/               # PR 模板、CI 脚本与工作流
```

完整目录说明见 [docs/zh/appendix/dir_structure.md](docs/zh/appendix/dir_structure.md)。

## 版本配套

选择 CANN 版本时，先查目标算子的测试报告，再核对 [CI 编译镜像](.gitcode/workflows/)和[社区版本说明](https://gitcode.com/cann/release-management)。

## 源码下载

```bash
git clone https://gitcode.com/cann/mat-chem-sim-pred.git
cd mat-chem-sim-pred
```

## 环境准备

- 推荐 Linux 和 Bash。仅查看清单或运行目录契约测试时无需 CANN。编译 Ascend C 时，先按安装路径加载 CANN Toolkit，例如 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`。
- Python 3.9+（参考实现与测试）。
- CMake >= 3.16、支持 C++17 的编译器；GTest 可选（缺失时跳过 C++ UT）。
- 基础依赖一键安装（Ubuntu / Debian、RHEL / CentOS / openEuler）：

```bash
bash install_deps.sh
```

Python 依赖见 [requirements.txt](requirements.txt)。在 NPU 环境中请保留与 CANN 配套的 PyTorch 和 torch_npu 版本。部分参考项目还需要专用依赖，见[安装说明](docs/zh/install/quick_install.md)。

## 快速开始

```bash
# 1. 查看仓库发现的算子与暂缓清单（无需 CANN）
bash build.sh --list

# 2. 核对清单是否覆盖所有常规构建算子（需要 pytest，无需 CANN / NPU）
python -m pytest tests/ut/test_repo_layout.py::test_docs_op_list_covers_every_operator -q

# 3. 运行 CPU 参考测试（需要项目依赖，无需 NPU）
bash build.sh --python experimental/small_data
```

加载 CANN 环境后，按需选择以下命令：

```bash
# 编译单个已纳入常规构建的算子
bash build.sh pid/pid_fopdt_basis_gemm_fit

# 编译并要求运行已注册的 CTest 用例（需 GTest）
bash build.sh md/mace_scatter_mul_add --test --ut=required -j2

# 聚合编译常规构建范围内的算子，也可用 -DMATCHEM_OP=<path> 只编一个
cmake -S . -B build && cmake --build build -j
```

更多参数：`bash build.sh --help`；增量门禁与 CI 用法见 [docs/zh/QUICKSTART.md](docs/zh/QUICKSTART.md)。

## 学习教程与文档

| 文档 | 说明 |
|---|---|
| [文档中心](docs/zh/README.md) | 跨算子文档索引与阅读路径 |
| [快速入门](docs/zh/QUICKSTART.md) | 环境、构建、测试与增量门禁 |
| [算子清单](docs/zh/op_list.md) | 逐项查找算子功能、常规构建状态和 Python 参考项目 |
| [目录结构](docs/zh/appendix/dir_structure.md) | 每个目录的职责与放置规则 |
| [算子包](docs/zh/appendix/operator_package.md) | custom opp 打包、安装、实机验证与多芯片说明 |
| [算子标准](docs/zh/appendix/operator_standard.md) | 正规算子的六条标准、分批治理与 OPP 实机验证记录 |
| [算子后端](docs/zh/appendix/operator_backend.md) | Ascend C / PyPTO 双后端与 op.yaml 契约 |
| [贡献模板](template/) | 算法说明、API、测试架构与算子骨架模板 |
| [教程 Notebook](tutorial/README.md) | 环境配置、Ascend C 基础与领域实践教程 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 贡献流程、目录与交付件要求、测试与 PR 规范 |
| [AGENTS.md](AGENTS.md) | 面向 AI Agent 的可执行约束 |
| [FAQ.md](FAQ.md) | 常见问题解答 |

## 贡献

Fork → 开发测试 → 提交 PR → SIG Review → 合入。提交前请至少运行：

```bash
git diff --check
pre-commit run --all-files
python -m pytest tests/ut -q
```

新增 Ascend C 算子时，在已登记的算子族下新建含 `CMakeLists.txt` 的直接子目录。一般无需修改 `build.sh` 或顶层 CMake；请同步更新[算子清单](docs/zh/op_list.md)、本页能力矩阵与算子族入口，并对照 `bash build.sh --list` 检查。
目录命名、交付件要求、风格建议与参考实现策略见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 参考资源

| 类别 | 仓库 |
|---|---|
| 基础框架 | [opbase](https://gitcode.com/cann/opbase)（算子开发基础库） |
| 算子库 | [ops-math](https://gitcode.com/cann/ops-math)、[ops-nn](https://gitcode.com/cann/ops-nn)、[ops-blas](https://gitcode.com/cann/ops-blas)、[ops-sparse](https://gitcode.com/cann/ops-sparse) |
| 开发与测试 | [cann-samples](https://gitcode.com/cann/cann-samples)、[ops-test-kit](https://gitcode.com/cann/ops-test-kit)、[oam-tools](https://gitcode.com/cann/oam-tools) |
| 迁移与生成 | [pypto](https://gitcode.com/cann/pypto)、[cann-learning-hub](https://gitcode.com/cann/cann-learning-hub) |

## 维护团队

维护成员、职责分工和 PR 合入流程见 [MAINTAINERS.md](MAINTAINERS.md)。

## 许可证

[Apache License 2.0](LICENSE)。安全声明见 [SECURITY.md](SECURITY.md)，变更记录见 [CHANGELOG.md](CHANGELOG.md)。
