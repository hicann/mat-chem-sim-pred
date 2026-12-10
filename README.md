<div align="center">

# mat-chem-sim-pred

[![license](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![docs](https://img.shields.io/badge/docs-docs%2Fzh-green.svg)](docs/zh/README.md)
[![contributing](https://img.shields.io/badge/contributing-CONTRIBUTING-teal.svg)](CONTRIBUTING.md)

</div>

---

## 最新动态

- [2026/12] 完成全仓一级算子族布局迁移（`md/`、`pde/`、`graph/`、`geometry/`、`pid/`、`time_series/`、`experimental/`），补齐全量算子清单（[docs/zh/op_list.md](docs/zh/op_list.md)）与文档中心（[docs/zh/README.md](docs/zh/README.md)），并接入 `opp-package` 手动打包与实机安装验证。
- [2026/12] 新增 `experimental/matrca/`（材料性能根因分析 PyTorch 参考实现），并放宽算子贡献的文件布局、风格建议与分阶段性能材料要求（见 [CONTRIBUTING.md](CONTRIBUTING.md)）。
- [2026/11] 仓库骨架对齐 CANN 算子仓：统一 `build.sh` 与顶层 CMake 入口，算子族、暂缓构建清单、Python 参考项目与目标 SOC 收敛到 `cmake/variables.cmake` 单一配置源。

## 概述

mat-chem-sim-pred 是 [CANN](https://www.hiascend.com/software/cann) 面向**工业制造**的领域算子仓：以材料、化学与过程工业为起点，服务工业制造中**研发**（设计、仿真、试制）与**生产**（控制、质量、运行优化）两类负载，把工业模型里"框架不支持或需要多次 kernel launch"的子图，下沉为可独立编译、可参考验证、可 benchmark 的 Ascend C 算子。

核心定位：**工业制造模型的 NPU 融合算子底座**。上游是材料与分子模拟、PDE / 结构仿真、图与几何表征、过程控制、生产时序等工业模型；下游是 CANN 上的单 kernel 替换。

仓库名 `mat-chem-sim-pred` 保留历史（材料 / 化学 / 模拟 / 预测）。能力边界已从流程工业扩展到工业制造的研发与生产；目录按能力族组织，不按行业切分——同一族可以服务材料、流程工业或离散制造。

边界：

- 收入：有明确工业任务、有 aclnn / Host API、有独立正确性基准与精度阈值、有可复现验证说明的算子。
- 不收：行业应用、工艺包、模型训练框架、数据集与一次性实验代码；探索性原型与参考实现留在仓外或 `experimental/`。
- 只解决"计算子图在 NPU 上跑得快且可验证"，不承担产线编排、MES/APC 集成或业务闭环。

算子总数、常规构建范围与逐项说明见 [docs/zh/op_list.md](docs/zh/op_list.md)。

## 研发与生产两类负载

| 阶段 | 典型任务 | 已落地算子族 | 规划方向 |
|---|---|---|---|
| 研发（设计 / 仿真 / 试制） | 分子与材料模拟、PDE / 结构 / 流体仿真、几何与结构表征、小数据寻优、配方根因分析 | `md/`、`pde/`、`graph/`、`geometry/`、`experimental/` | ML 势、材料性质与结构生成、CAD / 网格几何、仿真代理 |
| 生产（控制 / 质量 / 运行） | 过程控制与整定、生产时序预测、质量异常追溯、设备健康、排产与能耗优化 | `pid/`、`time_series/`、`experimental/matrca/` | 质量与检测、设备健康、生产运行优化 |

行业覆盖（需求来源，不是目录划分）：

| 行业 | 研发 | 生产 |
|---|---|---|
| 材料与化工 | 已覆盖：`md/`、`graph/`、`geometry/`、`experimental/` | 已覆盖：`pid/`、`time_series/`、`experimental/matrca/` |
| 流程工业（冶金、建材、造纸等） | 部分覆盖：`pde/` | 已覆盖：`pid/`、`time_series/`；质量与运行规划中 |
| 离散制造（装备、汽车、电子等） | 规划：`pde/`、`geometry/` 的几何能力可复用 | 规划：质量检测、设备健康、排产调度 |

> 规划项的完整清单与状态见 [roadmap.md](roadmap.md)；已入库算子与常规构建状态见 [docs/zh/op_list.md](docs/zh/op_list.md)。

## 能力矩阵

| 能力族 | 目录 | 阶段 | 算子目录数 | 常规构建 | 服务场景 |
|---|---|---|---:|---:|---|
| 分子与材料模拟（AI4MD） | [`md/`](md/README.md) | 研发 | 7 | 0 | 经典力场、静电求和、约束、积分、耗散粒子动力学、DeepMD 描述子 |
| 连续介质仿真（AI4PDE） | [`pde/`](pde/README.md) | 研发 | 3 | 0 | PINN / FNO / DeepONet 推理；结构、流体、传热仿真代理的基础 |
| 图学习（graph） | [`graph/`](graph/README.md) | 研发 | 20 | 18 | CSR 图传播、图注意力、图池化；可复用于分子图、社交图、CAD 装配图 |
| 点云与分子几何（geometry） | [`geometry/`](geometry/README.md) | 研发 | 6 | 5 | 点云邻域/采样、点对特征、DimeNet/GemNet 多体几何；可复用于 CAD / 扫描表征 |
| PID 整定全流程（PIDModelFit） | [`pid/`](pid/README.md) | 生产 | 12 | 12 | 模型辨识 → 诊断 → 整定 → 仿真选优 → 评估 |
| 生产时序预测（TimeSeriesForecast） | [`time_series/`](time_series/README.md) | 生产 | 21 | 3 | SSM 扫描、lag 聚合、LSH 分桶、TimesNet/KAN/Anomaly Transformer 融合；可用于工艺与设备信号 |
| **合计** | | | **69** | **38** | 其余 **31 个算子暂缓构建**，集中在 `cmake/variables.cmake` 的 `MATCHEM_SKIP_OPERATORS` 登记，待逐项修复并验证后恢复纳入构建 |

> 阶段说明：研发 = 设计、仿真、试制；生产 = 控制、质量、运行。规划中的生产域方向（质量检测、设备健康、运行优化）尚未形成算子族，见 [roadmap.md](roadmap.md)。

另有三个 Python 参考实现（在 `MATCHEM_PYTHON_OPERATORS` 单独登记，不计入 Ascend C 算子数）：[`experimental/dao`](experimental/dao/)、[`experimental/small_data`](experimental/small_data/README.md)（GP 回归 / 贝叶斯优化）与 [`experimental/matrca`](experimental/matrca/README.md)（材料性能根因分析）。

## 仓库结构

```text
mat-chem-sim-pred/
├── cmake/                  # 构建配置与算子族单一配置源（variables.cmake）
├── common/                 # 跨算子公共层（inc / src / tests 与 Python 公共模块）
├── md/                     # 研发域：分子与材料模拟算子族（7）
├── pde/                    # 研发域：连续介质仿真算子族（3 + pde_common）
├── graph/                  # 研发域：图学习算子族（20）
├── geometry/               # 研发域：点云与分子几何算子族（6）
├── pid/                    # 生产域：PID 整定算子族（12 + common / docs / e2e）
├── time_series/            # 生产域：生产时序算子族（21 + common / docs）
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

本仓源码随 CANN 社区版本发布。具体 tag 与 CANN 版本的对应关系，在 release 流程建立后登记到本表；
在此之前请以 `.gitcode/workflows/` 使用的编译镜像与 [release-management](https://gitcode.com/cann/release-management) 为准。

## 环境准备

- CANN Toolkit（含 Ascend C 编译链）；使用前 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`。
- Python 3.9+（参考实现与测试）。
- CMake >= 3.16、支持 C++17 的编译器；GTest 可选（缺失时跳过 C++ UT）。
- 基础依赖一键安装（Ubuntu / Debian、RHEL / CentOS / openEuler）：

```bash
bash install_deps.sh
```

无 NPU 的机器仍可运行目录契约测试与 Python 参考测试，见 [快速开始](#快速开始) 与 [docs/zh/install/quick_install.md](docs/zh/install/quick_install.md)。

## 源码下载

```bash
git clone https://gitcode.com/cann/mat-chem-sim-pred.git
cd mat-chem-sim-pred
```

## 快速开始

```bash
# 1. 查看仓库发现的算子与暂缓清单（无需 CANN）
bash build.sh --list

# 2. 目录契约与打包契约测试（无需 CANN / NPU）
python -m pytest tests/ut -q

# 3. 编译单个已纳入常规构建的算子（需要 CANN）
bash build.sh pid/pid_fopdt_basis_gemm_fit

# 4. 编译并跑 ctest（需要 CANN；GTest 缺失时自动跳过 UT）
bash build.sh --ops=pid_fopdt_basis_gemm_fit,selective_scan_1d --test

# 5. Python 参考实现测试（无需 NPU）
bash build.sh --python experimental/small_data

# 6. 按文件清单增量跑参考测试
bash build.sh --reference-test pid/,time_series/,graph/,geometry/ -f pr_filelist.txt -j8

# 7. 顶层聚合编译（需要 CANN；默认全部纳入构建算子，也可 -DMATCHEM_OP=<path> 只编一个）
cmake -S . -B build && cmake --build build -j
```

更多参数：`bash build.sh --help`；增量门禁与 CI 用法见 [docs/zh/QUICKSTART.md](docs/zh/QUICKSTART.md)。

## 学习教程与文档

| 文档 | 说明 |
|---|---|
| [文档中心](docs/zh/README.md) | 跨算子文档索引与阅读路径 |
| [快速入门](docs/zh/QUICKSTART.md) | 环境、构建、测试与增量门禁 |
| [算子清单](docs/zh/op_list.md) | 69 个 Ascend C 算子目录（38 个纳入构建）与 Python 参考项目的逐项说明 |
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

新增算子不需要修改 `build.sh` 或顶层 `CMakeLists.txt`：把算子目录放进 `cmake/variables.cmake` 登记的族目录即可被发现。
目录命名、交付件要求、风格建议与参考实现策略见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 参考资源

| 类别 | 仓库 |
|---|---|
| 基础框架 | [opbase](https://gitcode.com/cann/opbase)（算子开发基础库） |
| 算子库 | [ops-math](https://gitcode.com/cann/ops-math)、[ops-nn](https://gitcode.com/cann/ops-nn)、[ops-blas](https://gitcode.com/cann/ops-blas)、[ops-sparse](https://gitcode.com/cann/ops-sparse) |
| 开发与测试 | [cann-samples](https://gitcode.com/cann/cann-samples)、[ops-test-kit](https://gitcode.com/cann/ops-test-kit)、[oam-tools](https://gitcode.com/cann/oam-tools) |
| 迁移与生成 | [pypto](https://gitcode.com/cann/pypto)、[cann-learning-hub](https://gitcode.com/cann/cann-learning-hub) |

## 维护团队

本仓库由多家单位联合维护，按 CANN 社区惯例设 Maintainer / Committer 两级角色，详见 [MAINTAINERS.md](MAINTAINERS.md)：成员名单、参与方分工、角色职责与合入流程均在该文件维护。

## 许可证

[Apache License 2.0](LICENSE)。安全声明见 [SECURITY.md](SECURITY.md)，变更记录见 [CHANGELOG.md](CHANGELOG.md)。
