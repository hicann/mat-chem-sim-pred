# 目录结构

新增文件时按以下目录职责选择路径。如有冲突，以[贡献指南](../../../CONTRIBUTING.md)为准。

## 顶层

```text
mat-chem-sim-pred/
├── .gitcode/                       # PR 模板、门禁脚本与 CI 工作流
├── cmake/
│   ├── variables.cmake             # 唯一配置源：算子族、暂缓清单、Python 项目、SOC 与共享目录
│   ├── ops.cmake                   # 算子发现（CMake 侧，与 build.sh 同口径）
│   ├── op_prelude.cmake            # 仓根统一探测 CANN、配置工具链
│   ├── operator.cmake              # 算子公共构建宏和目标组合
│   └── MaceTorchExtension.cmake    # MACE 的 PyTorch 扩展构建辅助函数
├── common/                         # 跨算子公共层（C++ 头文件与 Python 公共工具）
│   ├── inc/{op_host,op_kernel,op_api}/
│   ├── src/                        # 确有跨族 C++ 实现时新增，当前为空
│   └── tests/                      # 公共层 UT 占位
├── md/                             # 分子动力学、DeepMD 描述子与 MACE（14）
├── pde/                            # AI for PDE 算子族（3 + pde_common）
├── graph/                          # 图学习算子族（20）
├── geometry/                       # 点云与分子几何算子族（6）
├── pid/                            # PID 整定算子族（12 + common / docs / e2e）
├── time_series/                    # 时序预测、信号监测与控制（34 + common / docs）
├── docs/
│   ├── standards/                  # 跨算子单元标准
│   └── zh/                         # 文档中心（跨算子文档）
├── examples/                       # 跨算子示例（当前占位）
├── experimental/                   # 试验区与 Python 参考实现（dao、small_data、matrca）
├── scripts/
│   ├── lib/{common,config,ops}.sh  # 日志 / 配置解析 / 算子发现
│   ├── build_options.sh            # 参数与帮助
│   ├── build_single.sh             # 单算子编译与清理
│   ├── build_python.sh             # Python 项目测试
│   ├── build_reference.sh          # 参考实现测试
│   ├── check_style.py              # 非阻断风格与拼写建议
│   ├── package_opp.sh              # Ascend C custom opp 打包
│   ├── package_pypto.sh            # PyPTO 打包
│   └── verify_opp_package.sh       # 算子包隔离安装与实机 smoke 验证
├── template/                       # 文档与代码模板（含 pypto_op 模板）
├── tests/
│   ├── README.md
│   └── ut/                         # 全仓目录契约、打包契约与参考策略测试（无需 CANN）
├── tutorial/                       # 教程 notebook
├── CMakeLists.txt                  # 顶层入口：公共层 + 算子聚合
├── build.sh                        # 统一构建入口
├── install_deps.sh                 # 构建依赖安装
├── requirements.txt                # Python 测试/参考实现基础依赖
├── version.cmake                   # 版本与 CANN 依赖声明
├── classify_rule.yaml              # 开源/交付范围分级
├── CHANGELOG.md
├── MAINTAINERS.md
├── README.md  CONTRIBUTING.md  AGENTS.md  SECURITY.md  FAQ.md  roadmap.md
├── LICENSE  OAT.xml  .clang-format  .pre-commit-config.yaml  .gitattributes
└── Third_Party_Open_Source_Software_List.yaml / _Notice
```

## 算子族

一级目录即能力边界。上图括号内数字为目录总数，常规构建数及暂缓名单见[算子清单](../op_list.md)。

| 族 | 阶段 | 服务对象 | 典型上游 |
|---|---|---|---|
| `md/` | 研发 | 分子动力学、径向描述子、周期邻居表与等变张量计算 | LAMMPS / GROMACS / DeepMD-kit / MACE |
| `pde/` | 研发 | 连续介质与 PDE 仿真 | PINN / FNO / DeepONet、结构/流体/传热代理 |
| `graph/` | 研发 | CSR 图传播、图注意力、图池化 | PyG；可复用于分子图、社交图、CAD 装配图 |
| `geometry/` | 研发 | 点云、点对特征、分子多体几何 | PointNet++、DimeNet、GemNet；可复用于 CAD / 扫描 |
| `pid/` | 生产 | 过程模型辨识与整定 | FOPDT / IPDT / SOPDT、ZN / IMC / CC |
| `time_series/` | 生产 | 时序预测、概率损失、设备信号监测与控制 | Mamba、Reformer、Kairos、Moirai2、Toto2、Kalman、CUSUM、MPC |

族的增删改在 `cmake/variables.cmake` 的 `MATCHEM_OP_CATEGORIES` 登记，构建脚本与 CMake 自动跟随。

## 算子目录

以下是可按算子规模裁剪的完整组织方式：

```text
<op>/
├── CMakeLists.txt        # Ascend C 构建目标；统一从仓根选择本算子
├── README.md             # 必需：功能、输入输出、构建与测试命令、精度与性能摘要
├── msopgen/              # Ascend C 算子原型 JSON（纳入构建的正式算子提供）
├── docs/                 # 可选：算法、API、benchmark、测试报告（也可集中在 README）
├── op_host/              # 参数校验、tiling、workspace、Host launcher
├── op_kernel/            # Ascend C device kernel 与 __aicore__ 入口
├── examples/             # 可独立运行的 ACL/ACLNN smoke 示例
├── reference/            # 可选布局：独立正确性基准也可放共享模块或测试内部
└── tests/                # 正确性、C++ UT、benchmark、E2E
```

约定：

- 算子目录名必须小写下划线；契约测试（`tests/ut/test_repo_layout.py`）会拒绝新增的不合规命名。
- 正式算子至少包含 `CMakeLists.txt`、`README.md`、`op_host/`、`op_kernel/`、`examples/`、`tests/`；纳入构建的新增 Ascend C 算子需提供 `msopgen/*.json`（R7）。
- 算法、API、精度阈值和验证说明可集中在 `README.md`，不强制拆分为多份子文档；独立正确性基准不限定固定 `reference/` 目录，但测试必须有真实断言。
- 存量缺口基线记录在 `tests/ut/test_repo_layout.py` 的 `BASELINE` 中，只允许缩小、不允许新增。
- 一个算子一个目录；探索性原型与纯 Python 参考实现放 `experimental/`。

## 族级 `common/`

`pid/common/`、`time_series/common/` 只服务本族；`graph/`、`geometry/` 的共享头直接放在族根（在 `cmake/variables.cmake` 的 `MATCHEM_DIRECT_MATCH_DIRS` 登记）。
提升到顶层 `common/` 的条件：出现第二个族的使用方，且语义完全一致。

## 构建入口

```bash
bash build.sh pid/pid_fopdt_basis_gemm_fit   # 单算子：build/pid/pid_fopdt_basis_gemm_fit/
cmake -S . -B build/all && cmake --build build/all -j 4
cmake -S . -B build/one -DMATCHEM_OP=time_series/selective_scan_1d && cmake --build build/one -j 4
```

统一入口从仓根运行，不假定每个算子都能 `cmake -S <算子目录>` 自举。默认未探测到 CANN 时只配置，设 `MATCHEM_REQUIRE_CANN=1` 可要求编译环境完整。新增算子或算子族都不需要修改 `build.sh` / 顶层 `CMakeLists.txt`。
