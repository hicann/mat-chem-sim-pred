# CHANGELOG

> 记录仓库级重要变更，按时间倒序。算子自身的算法/性能变更写在该算子的 `docs/` 与 PR 中。

## Unreleased — 2026-12

目录重整和构建门禁先在 OpenCANN 镜像仓完成验证，再合入 CANN 主仓。

### 新增

- 新增[文档中心](docs/zh/README.md)、[维护团队说明](MAINTAINERS.md)、第三方软件清单与声明，并补充依赖安装脚本和版本配置。
- 截至 2026-12-22，[算子清单](docs/zh/op_list.md)收录 89 个 Ascend C 算子目录（58 个纳入常规构建、31 个暂缓构建），另列 DAO、SmallData 和 MatRCA 三个 Python 项目。
- 分子模拟新增 7 个 MACE 算子，覆盖周期近邻、等变张量积、消息聚合与对称收缩，见[算子族说明](md/README.md)和[性能测量](md/benchmark.md)。
- [生产时序](time_series/README.md)补充卡尔曼滤波、CUSUM 报警、约束 MPC 和九分位排序；新增 9 个预测与训练算子，涉及 ETS、Theta、Gated DeltaNet、Kairos、Moirai 2.0、MinT、混合高斯 CRPS 和分位数损失梯度。
- 实验区新增 `experimental/matrca/`：面向材料研发与生产的根因分析（SHAP 归因 + PC 因果发现 + 约束反事实）PyTorch 参考实现。
- OPP 打包与实机验证：`opp-package_mat-chem-sim-pred` 手动流水线与 `scripts/verify_opp_package.sh` 完成 `fused_rfft_spectral_filter` 的 Ascend910B1 打包、隔离安装与 910B3 实机 ACLNN 数值验证。
- CI 新增 `CodeCheck_staticcheck_md_check`，并切换至社区集中式静态检查工作流。

### 变更

- 按能力划分六个一级算子族；`experimental/` 单列原型与参考项目。PID 的 12 个算子全部纳入常规构建与门禁。
- 从仓根运行 CTest 时会遍历子目录。构建脚本在执行 CTest 前检查用例数，未注册用例时返回失败。
- 修复部分时序算子和 PME 在流同步失败时过早释放资源的问题。
- MatRCA 改用训练集计算标准化参数，并修正单列目标的 R² 评分。SmallData 修复了模型迁移时缓存的设备和类型不一致、重新拟合失败后原状态丢失等问题。
- 放宽算子贡献的文件布局、风格建议与分阶段性能材料要求：风格排版（`clang-format`、`ruff-format`、`codespell`）改为非阻断提示；Python 参考测试默认 `--reference=auto`，不强制固定 `reference/` 目录。

## v0.2.0 — 2026-10-19（演进基线）

算子族收平为一级目录，构建入口收敛到顶层 CMake。

### 变更

- CI：算子发现、共享目录、UT/reference 强度下沉到 `build.sh`，新增 `--python-tests[=cpu|npu|all]`、`--ut=auto|required|off`、`--reference=auto|required|off`、`--shard=i/N`，`--common-dirs` 默认由 `cmake/variables.cmake` 推导。
- 算子包：新增 `scripts/package_opp.sh`、`build.sh --package` 和手动流水线 `opp_package.yml`，支持把带 `msopgen/*.json` 的算子打成 CANN custom opp `.run`；`MATCHEM_SOCS` 登记 910B/910C/950。
- 治理：新增目录契约 R7（算子提供 `msopgen/*.json`）和《算子标准与治理》文档，以棘轮基线逐批收敛存量缺口。
- 结构：拆分为 `md/`、`pde/`、`graph/`、`geometry/`、`pid/`、`time_series/` 六个一级算子族，并将存量算子目录统一为小写下划线命名。
- 后端：新增 `op.yaml` 契约与 `--backend=ascendc|pypto` 分派；PyPTO 复用 Compile/UT 拓扑，默认由 `PYPTO_ENABLED` 控制启用。
- 文档：仓库定位从“材料/化学/流程工业”扩展为**工业制造的研发与生产**，构建研发域与生产域两类负载的能力地图。
- 算子 `CMakeLists.txt` 收敛至 `cmake/op_prelude.cmake`，同时支持顶层聚合与单算子独立配置。

## v0.1.0 — 2026-10-19（骨架基线）

仓库骨架对齐 CANN 算子仓（ops-math / ops-nn）范式，不改变算子的编译产物与对外 API。

### 新增

- 顶层 `CMakeLists.txt`、`cmake/variables.cmake`、`cmake/ops.cmake` 与 `common/` 跨算子公共层。
- `scripts/` 拆分 `build.sh` 的配置解析、算子发现、单算子编译、Python 与参考测试逻辑。
- `tests/ut/` 目录契约棘轮测试（无需 CANN/NPU）。
- `docs/zh/` 文档中心结构。
