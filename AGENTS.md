# AGENTS.md — mat-chem-sim-pred 开发指南

本文件面向在本仓库中修改代码的 AI Agent 与开发者，定义可执行的仓库约束、验证方式和交付标准。它是贡献指南的精简工作指引；算子目录、PR、CLA、许可证和交付件的完整规则以 [CONTRIBUTING.md](CONTRIBUTING.md) 为准。若本文件与 GitCode 页面、CI、CLA 机器人或维护者要求冲突，依次以它们为准。

## 1. 仓库与工作边界

- 这是基于 CANN / Ascend C 的**工业制造**领域算子仓库：以材料、化学与过程工业为起点，服务研发（设计、仿真、试制）与生产（控制、质量、运行优化）两类负载；算子按能力族放在 `md/`、`pde/`、`graph/`、`geometry/`、`pid/`、`time_series/` 六个一级目录。
- 顶层 CMake 默认聚合纳入常规构建的算子（需 CANN）。在仓根用 `bash build.sh <族>/<算子名>` 构建单个算子；只有算子文档明确支持时才单独配置子目录。
- 只想配置公共层、不装 CANN 时，用 `cmake -S . -B build -DMATCHEM_BUILD_OPS=OFF`。
- 修改前先阅读目标目录的 `README.md`、`CMakeLists.txt`、`docs/`、`tests/` 及相邻同类算子；优先复用同级 `common/` 中确有跨算子共性的逻辑。
- 不要擅自修改无关算子、批量格式化全仓库、提交构建产物、临时脚本、日志或测试缓存。
- 不要将探索性原型与正式交付算子混在同一 PR；公开算子保持独立目录、Host API、kernel 入口和测试。

## 2. 目录与交付要求

新增正式算子使用小写下划线命名，并放在合适的业务子目录：

```text
<op>/
├── CMakeLists.txt
├── README.md
├── docs/
│   ├── algorithm.md
│   ├── api_reference.md
│   ├── benchmark.md
│   └── test_report.md              # 推荐组织方式，内容也可合并到 README
├── op_host/                         # 参数校验、tiling、workspace、Host launcher
├── op_kernel/                       # Ascend C device kernel 与 __aicore__ 入口
├── examples/                        # 可独立运行的 ACL/ACLNN smoke 示例
├── reference/                       # 可选布局；可用独立 golden 或测试内预期值替代
└── tests/                           # 正确性、C++ UT、smoke、benchmark 或 E2E
```

- 以 `template/` 中的 `operator_example.md`、`algorithm.md`、`test_architecture.md` 为模板。
- 算子族、暂缓算子、Python 算子与共享目录登记在 `cmake/variables.cmake`；新增算子无需修改 `build.sh` 或顶层 `CMakeLists.txt`。
- 新增常规构建的 Ascend C 算子需提供 `msopgen/*.json`，同步[算子清单](docs/zh/op_list.md)、根 README 能力矩阵和族入口。多阶段实现按目录计一次，不能以扩充测试豁免名单替代交付件。
- 新增或恢复算子按[准入要求](CONTRIBUTING.md#新增算子准入)逐目录验证。核对实际构建、CTest 用例、独立基准和安装版数值结果。
  `SKIP`、`not_requested` 或仅生成 `.run` 不能证明设备验证通过。未测项附原因和补测计划，不能提前启用。
- 每个算子族在其 `README.md` 声明服务阶段（研发 / 生产）与“不在本族范围”的内容；新方向先说明对应工业任务，再决定是否建族。
- 算法、reference、Host API 和 kernel 实现必须语义一致；不得为了通过测试而让 reference 反向拟合当前错误实现。
- `README.md` 至少说明功能、应用场景、输入输出、构建与测试命令、适用阶段的性能摘要或未测说明。
- 数学定义、边界条件、NPU 策略、API、shape/dtype、workspace、错误条件和验证说明可集中在 README，或链接到共享文档；不强制拆成 `algorithm.md`、`api_reference.md`、`benchmark.md`、`test_report.md`。性能数据仍需说明环境、命令、规模和计时口径。
- 正确性基准可放在 `reference/`、`tests/assets/`、共享模块或测试内部，须说明来源并有实际断言。目录检查不再强制固定 `reference/`；Python 参考测试默认 `--reference=auto`，显式 `required` 保留旧目录契约。

## 3. 编码要求

### C++ / Ascend C

- 仓库 `.clang-format` 定义推荐排版。`clang-format`、`ruff-format`、`codespell` 作为独立的只读风格建议运行，不阻断 PR；五个存量算子的 clang-format 豁免路径仍以 `.pre-commit-config.yaml` 为准。
- 保持 Host 与 kernel 职责清晰：Host 负责参数、shape/dtype、workspace 和 tiling 校验；kernel 只处理已验证的设备端计算。
- 自查打包和源码两种目录下的头文件、Tiling 布局、流水线同步、尾块、跨核写回和工作区复用。超限输入须拒绝或按文档回退。
- 所有尺寸、字节数和索引乘法使用 `int64_t` 或 `size_t` 提升后计算，避免 32 位溢出。
- 检查所有 `malloc`、`new (std::nothrow)`、`aclrtMalloc` 及 ACL/CANN 调用的返回值；失败路径必须释放已取得的资源并返回明确错误。
- 对外部尺寸、空指针、shape/dtype、范围、workspace 和设备缓冲区边界进行校验，禁止依赖未验证的隐式前提。
- 安全修复在修复位置添加 `CWE-xxx fix:` 注释，说明受控的缺陷类型。

### Python 与通用质量

- Python 代码必须通过 `ruff check --isolated --select E9,F` 的语法/Pyflakes 检查；`ruff format` 为风格建议。测试使用 `pytest`，避免依赖不可复现的随机状态。
- 遵循现有命名、注释密度、错误处理和文档语言；新增公开接口时同步更新文档和示例。
- 不提交密钥、访问令牌、个人数据、二进制大文件或未经许可的第三方代码。引入第三方内容时，在文档和 PR 中注明来源与许可证。

## 4. 许可证与合规

- 仓库整体采用 Apache License 2.0，详见 [LICENSE](LICENSE)。
- 新增或实质修改的源代码、脚本和构建配置文件必须使用对应格式的 CANN Open Software License Agreement Version 2.0 版权头；具体要求以 [CONTRIBUTING.md](CONTRIBUTING.md) 和 [OAT.xml](OAT.xml) 为准。
- 普通 Markdown 文档默认不强制添加版权头；已有版权和许可证声明必须保留。
- 第三方内容须保留原声明，并在 PR 中注明来源和许可证。
- 提交前运行可用的 License、Copyright 和 SCA 检查；不合规文件可能阻塞合入。
- 禁止纳入：`build/`、编译产物、`__pycache__/`、`*.pyc`、`*.pyo`、`*.pyd`、临时日志、远端环境文件、`PR-error/`。

## 5. 本地验证

先从变更范围最小的检查开始；没有 CANN/NPU 环境时，不要伪造结果，必须在 PR 中说明未运行的项目和原因。

```bash
# 所有变更的基础检查
git diff --check
pre-commit run --all-files
python -m pytest tests/ut -q

# 可选：查看排版与拼写建议（只读；发现问题会返回非零，但 CI 不将此任务作为门禁）
python scripts/check_style.py --all-files

# 变更 Python 文件或 reference
python -m compileall -q <changed-python-path>
python -m pytest <op>/tests/test_<op>.py -q

# 在仓根构建并要求执行 CTest（示例需 CANN、GTest 和已注册的用例）
bash build.sh md/mace_scatter_mul_add --soc=Ascend910B1 --test --ut=required -j2
# 实机 smoke 的依赖与命令以对应 README 为准，部分示例需先打包、安装。
```

- 变更公共代码时，运行所有受影响算子的测试；只验证一个调用方不足以证明兼容性。
- 正确性测试至少覆盖：小规模确定性输入、随机输入、边界输入、非法参数及与独立正确性基准（reference、golden 或解析预期值）的对比。
- 在文档和 PR 中明确精度阈值，报告 `max_abs_err`、`max_rel_err`、`mismatch_count`、`nan_count` 等适用指标；涉及选优时还应验证最优索引和关键业务指标。
- 性能材料按 CONTRIBUTING 第 5.6 节区分新增功能、性能优化和正式性能发布。首次适配可提供代表性初测或说明缺少环境等未测原因，不设统一加速倍数门槛；优化须给同条件前后对比，正式性能发布须覆盖声明范围。凡报告数据，应写清比较基线、实际计时口径、硬件、CANN 版本、SOC_VERSION、输入规模、dtype、重复次数和数据搬运是否计入。

## 6. CI 工作流事实

工作流定义在 `.gitcode/workflows/`，PR 事件（`open` / `update` / `reopen`）自动触发；评论 `/compile`（或 `compile`）用于手动重跑。提交前应确保变更可通过以下检查：

| 工作流 | 实际覆盖内容 |
|---|---|
| [PR 门禁](.gitcode/workflows/mat-chem-sim-pred_actions.yml) | PreBuild 准备镜像和文件清单；Compile 执行静态检查和分片编译；ReferenceTest 独立运行受影响的参考测试；UT 执行分片测试。PyPTO 专项任务由 `PYPTO_ENABLED` 控制。 |
| [OPP 打包](.gitcode/workflows/opp_package.yml) | 手动触发，验证打包和隔离安装；按配置执行实机 smoke，独立于常规 PR 门禁。 |

- Compile 阶段另有 `Style_Advisory`：只检查变更文件的排版和拼写，允许失败；文档静态检查使用社区集中式工作流。

- 本地复验按[快速入门](docs/zh/QUICKSTART.md)准备文件清单，分别执行编译、参考测试和 UT。确认测试实际运行，区分通过和跳过。

- CI 对 PR 的 merge commit 执行检查，并启用按 MR 的并发抢占；排查失败时以 merge commit 和流水线日志为准。
- 新增目录或测试后，确认工作流能实际发现并运行它。若尚未接入 CI，在 PR 中明确说明，并补充对应工作流或后续接入计划。

## 7. Git、提交与 PR

- 一个分支和一个 PR 只处理一个可评审主题；基于上游最新 `master` 开发。
- 分支建议：`feature/<op-name>`、`fix/<topic>`、`docs/<topic>`、`test/<topic>`、`benchmark/<op-name>`。
- Commit 与 PR 标题使用：`feature:`、`fix:`、`docs:`、`test:` 或 `benchmark:`，描述简洁且对应实际变更。
- 提交前检查 `git status --short --branch`，仅暂存有意提交的文件。
- PR 描述必须包含：变更范围、公开 API/兼容性影响、算法或实现说明、实际执行的测试命令与结果、未执行测试及原因、性能与精度数据（如适用）。
- 提交者/共同作者邮箱必须满足 CLA 要求；不要使用匿名 `noreply` 邮箱。使用 AI 辅助时遵循仓库 `CONTRIBUTING.md` 的 Co-author 要求。

## 8. Agent 执行清单

- **开始前：**确认需求、阅读同类实现和相关文档、识别 API/兼容性/测试影响。
- **修改时：**保持变更最小且可回滚，同步代码、reference、测试、文档和构建配置。
- **完成前：**运行可用验证，审查 `git diff` 与 `git diff --check`，如实报告修改、测试结果、限制和未验证项。
