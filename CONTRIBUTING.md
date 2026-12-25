<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# mat-chem-sim-pred 算子贡献指南

本指南介绍如何为 [mat-chem-sim-pred](https://gitcode.com/cann/mat-chem-sim-pred) 开发、验证和提交 Ascend C 算子。如与 GitCode 页面提示、CLA 机器人指令或维护者要求有出入，以 GitCode 页面和上游维护者要求为准。

---

## 新增算子准入

新增或从暂缓清单恢复的正式 Ascend C 算子，合入常规构建前须让评审者能复现下列结果。
已有 PR 也请在描述或评论中补齐证据。纯文档、Python 项目和 PyPTO 后端不套用 Ascend C 的打包步骤。

| 检查项 | 评审时确认 |
|---|---|
| 业务与接口 | 说明工业场景、公式、输入输出、支持的芯片和限制。实现、原型、文档和独立基准一致。 |
| 构建与测试 | 从仓根能选择该目录，实际编译算子目标，CTest 有用例且执行成功；参考测试包含有效断言。 |
| 安装与调用 | 严格打包产生 `.run`，在新目录安装，链接安装版 ACLNN 库，设备输出与独立基准对照通过。 |
| 证据与合规 | 提供同一提交的环境、命令、结果、误差与未测范围；完成 CLA、版权、来源和社区门禁检查。 |

**暂缺设备时可以发起评审，但不能把未验证标成通过。** 可请具备环境的评审者补测，注明验证提交和结果。
证据不齐时暂不启用常规构建；探索性实现放在 `experimental/`。不得扩大 `BASELINE` 或用空测试绕过检查。
这是人工验收要求，不代表社区 CI 已自动执行 OPP 打包或设备测试。见[算子标准](docs/zh/appendix/operator_standard.md)。

## 1 仓库定位与已有算子

本仓库收录面向工业研发和生产的算子。新增算子请按计算任务选择目录，并说明使用场景、接口、独立正确性基准和精度阈值。仓库许可证见 [LICENSE](LICENSE)，源文件版权头要求见第 7 节。

### 1.1 仓库结构

```text
mat-chem-sim-pred/
├── md/            # 分子动力学、MACE 与族内共享实现
├── pde/           # AI for PDE 与 pde_common
├── graph/         # 图学习
├── geometry/      # 点云与分子几何
├── pid/           # PID 模型辨识与整定
├── time_series/   # 时序预测、滤波与控制
├── common/        # 跨算子公共层
├── cmake/         # 构建配置与算子族单一配置源（variables.cmake）
├── docs/zh/       # 文档中心
├── examples/      # 跨算子示例（占位）
├── experimental/  # 试验区与 Python 参考实现（dao、small_data、matrca）
├── scripts/       # build.sh 与 OPP 打包/校验的实现
├── tests/ut/      # 目录契约、打包契约与参考策略测试（无需 CANN）
└── template/      # 贡献模板
```

### 1.2 已有算子清单

完整清单与常规构建范围见 [docs/zh/op_list.md](docs/zh/op_list.md)，能力矩阵见 [README.md](README.md)。
新增算子前，先读同族已有算子的 `CMakeLists.txt`、`op_host/`、`op_kernel/` 与 `tests/`。
提交时请基于最新主分支核对 `bash build.sh --list`，同步清单明细、分族与合计、根 README 能力矩阵和族入口。同一算子的多个执行阶段不重复计数。解决清单冲突时需保留已合入的条目并重算总数。

---

## 2 提交流程

### 2.1 Fork 与克隆

1. 登录 GitCode，打开 https://gitcode.com/cann/mat-chem-sim-pred ，点击 Fork 到个人账号。
2. 本地克隆 fork 并添加上游远程：

```bash
git clone https://gitcode.com/<your-account>/mat-chem-sim-pred.git
cd mat-chem-sim-pred
git remote add upstream https://gitcode.com/cann/mat-chem-sim-pred.git
git remote -v
```

### 2.2 创建开发分支

每个 PR 单独建分支，基于上游最新 master：

```bash
git fetch upstream
git checkout -b feature/<op-name> upstream/master
```

分支命名约定：

| 前缀 | 用途 |
|------|------|
| `feature/<op-name>` | 新增算子 |
| `fix/<bug-topic>` | 修复缺陷 |
| `docs/<doc-topic>` | 文档补充 |
| `benchmark/<op-name>` | 性能基准 |

### 2.3 配置提交身份

提交前确认本地 Git 身份与 CLA 签署邮箱一致：

```bash
git config user.name "你的姓名"
git config user.email "签署CLA的邮箱"
git log -1 --pretty=fuller
```

CLA 检查以 commit 中的邮箱为准。不要使用 `****@noreply.gitcode.com` 匿名邮箱。如果 PR 包含多个 commit 作者，所有作者都需要完成 CLA 签署。

### 2.4 开发与本地验证

开发完成后，提交前至少运行以下检查：

```bash
git status --short --branch
git diff --check

# Python 语法检查
python -m compileall -q <changed-python-path>

# Python 测试
python -m pytest <op>/tests/test_<op>.py -q
```

正式 Ascend C 算子按以下步骤验证。先加载 CANN 环境，准备 GTest、测试依赖和可用设备。
在仓根执行，将示例换成自己的算子、目标 SOC 和逻辑设备号。只在可信环境运行已审阅的代码和安装包。

```bash
set -e
op=md/mace_scatter_mul_add
soc=Ascend910B1
device=0
work=$(mktemp -d)
export MATCHEM_REQUIRE_CANN=1
bash build.sh --list
python3 -m pytest tests/ut -q
bash build.sh "$op" --soc="$soc" --test --ut=required -j2
(cd "$op" && python3 -m pytest tests -q)
bash build.sh --package --package-require-all --framework=tf --soc="$soc" --package-out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" "$device"
cat "$work/pkg/verification.tsv"
```

核对清单含目标目录，`install` 和 `smoke` 两列均为 `passed`。`not_requested` 表示未执行设备示例。
`--list` 仅列出目录；仅配置成功、仅生成测试程序、零用例或 `SKIP` 都不能作为通过证据。
多算子 PR 按目录分别记录；公共代码变更覆盖受影响的调用方。无法执行的项目注明原因与补测安排。

### 2.5 提交与推送

```bash
git add <files>
git commit -m "feature: add <op> operator"
git push origin feature/<op-name>
```

### 2.6 创建 PR

在 GitCode 个人 fork 页面创建 Pull Request，目标选择上游仓库的默认分支。PR 标题使用类型前缀（见第 6.1 节），描述参见仓库 PR 模板（见第 6.3 节）。

### 2.7 CLA 检查

PR 创建后 GitCode 会自动触发 CLA 检查。如提示未签署：

1. 按 PR 页面或 [CLA签署指南](https://gitcode.com/cann/infrastructure/blob/main/docs/cla/cla%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md) 完成签署。
2. 个人贡献者选个人 CLA；企业员工按企业法人流程登记。
3. 签署后在 PR 评论区按机器人提示触发重新检查，如 `/check-cla`。
4. 如仍显示 `cann-cla/no`，检查 commit 邮箱：

```bash
git log --pretty=fuller
```

邮箱不一致时用 `git commit --amend --reset-author` 修正后 `push --force-with-lease`。

---

## 3 算子目录结构

### 3.1 标准目录

新建算子使用小写加下划线命名，按能力归属放入 `cmake/variables.cmake` 登记的一级算子族目录：

- 研发域：`md/<算子名>/`、`pde/<算子名>/`、`graph/<算子名>/`、`geometry/<算子名>/`；
- 生产域：`pid/<算子名>/`、`time_series/<算子名>/`；
- 尚未定型的原型或纯 Python 参考实现放入 `experimental/`。

以下是可按算子规模裁剪的完整结构（参考 `template/operator_example.md`）；文档允许集中在 README：

```
<op>/
├── CMakeLists.txt
├── README.md
├── msopgen/                    # 常规 Ascend C 算子：一份 JSON 数组描述公开入口
│   └── <op>_msopgen.json
├── opp/                        # 直调与安装接口不同时按需提供
│   ├── op_host/
│   ├── op_kernel/
│   └── test_aclnn_<op>.cpp
├── docs/
│   ├── algorithm.md
│   ├── api_reference.md
│   └── benchmark.md
├── op_host/
│   ├── <op>_host.h
│   ├── <op>_host.cpp
│   └── <op>_def.cpp
├── op_kernel/
│   └── <op>_kernel.cpp
├── examples/
│   └── test_aclnn_<op>.cpp
└── tests/
    ├── CMakeLists.txt
    ├── test_<op>.py
    ├── benchmark_<op>_aclnn.cpp
    ├── benchmark_<op>.py
    └── ut/
        ├── CMakeLists.txt
        └── op_kernel/
            ├── CMakeLists.txt
            └── test_<op>.cpp
```

正式 PR 至少包含：`CMakeLists.txt`、`README.md`、`op_host/`、`op_kernel/`、`examples/`、`tests/`。
新增纳入常规构建的 Ascend C 算子还需提供 `msopgen/*.json`，见[算子标准](docs/zh/appendix/operator_standard.md)与[打包说明](docs/zh/appendix/operator_package.md)。
算法、API、精度阈值、验证命令与结果必须说明清楚，但可集中写在 README，或链接到已有共享文档；
不强制为每个算子分别创建 `algorithm.md`、`api_reference.md`、`benchmark.md` 和 `test_report.md`。

### 3.2 公共模块复用

如果多个算子共享等价的数学逻辑（如 `pid/` 下三个 `*_basis_gemm_fit` 共用 basis-GEMM 底座），可以放在同级 `common/` 目录。但需满足：

- `common/` 只放真正跨算子复用的等价逻辑
- 不得把不同业务语义混成一个带 `family` 参数的大算子
- 每个公开算子仍需独立目录、独立 Host API、独立 kernel 入口、独立测试

`pid/` 的 `common/` 目录是可参考的实践案例：

```
pid/
├── common/
│   ├── pid_basis_gemm_fit_common.h
│   ├── pid_basis_gemm_fit_host_impl.h
│   ├── pid_basis_gemm_fit_kernel.h
│   ├── pid_basis_gemm_acl_smoke.h
│   └── pid_basis_gemm_reference.py
├── pid_fopdt_basis_gemm_fit/
├── pid_ipdt_basis_gemm_fit/
└── pid_sopdt_basis_gemm_fit/
```

---

## 4 交付件要求

### 4.1 代码交付件

| 交付件 | 说明 |
|--------|------|
| `op_kernel/` | Ascend C device-side kernel，包含 `__aicore__` kernel 入口 |
| `op_host/` | Host launch API、参数检查、workspace 管理、tiling、kernel launcher |
| `CMakeLists.txt` | 接入仓根构建和 CTest，不依赖本地绝对路径；不要求脱离仓根单独配置 |
| `msopgen/*.json` | 常规 Ascend C 必需；名称、顺序、属性、类型、格式和可选性须与注册及调用一致 |
| `opp/` | 按需提供安装版适配。复用真实计算实现，不以占位内核代替公开接口 |
| `examples/` | 最小 ACL/ACLNN smoke 示例：构造输入 → 调用算子 → 取回结果 → 校验 |
| `tests/` | Python correctness 测试、C++ smoke/UT；benchmark 材料按第 5.6 节的贡献阶段提供 |
| `common/` | 可选，仅放跨算子公共参考实现或公共底座 |

### 4.2 文档交付件

下表规定应说明的内容，文件名为推荐组织方式。简单算子可集中写在 README，复杂算子再拆分；
已有信息用链接引用即可，无需重复抄写。报告性能收益时仍须提供第 5.6 节要求的环境、命令和数据；
未执行的验证必须说明原因，不能以合并文档代替验证。

| 文档 | 必须说明的内容 |
|------|----------------|
| `README.md` | 算子功能、应用场景、输入输出、构建命令、测试命令、适用阶段的性能摘要或未测说明 |
| `docs/algorithm.md` | 数学定义、核心公式、算法流程、边界条件、NPU 实现策略（参考 `template/algorithm.md`） |
| `docs/api_reference.md` | Host API、参数、shape、dtype、workspace、返回值、错误条件 |
| `docs/benchmark.md` | 按第 5.6 节的贡献阶段提供适用环境、命令、规模、比较基线与计时口径；CPU 基线按需提供 |
| `docs/test_report.md` | 较大 PR 推荐附上，汇总构建、功能、精度、性能验证结果 |

### 4.3 参考实现

正式 PR 需提供独立的正确性基准，可使用以下任一形式，不强制放在名为 `reference/` 的目录中：

1. NumPy/Python reference — 适合公式和批量计算校验
2. PyTorch reference — 适合已有 PyTorch 生态或 tensor API 对齐
3. C++ reference — 适合 C++ smoke/UT 中逐元素对比
4. 测试内的确定性预期结果或 `tests/assets/golden.py` 等 golden — 适合小规模解析样例

reference 必须与文档中的数学定义一致，不能为通过测试而反向拟合当前实现。
README 应说明基准来源、所在位置和验证命令；无论采用哪种布局，都必须保留实际正确性断言。
Python 参考测试默认使用 `--reference=auto`：直接运行 pytest，由测试解析实际依赖，
缺失的 import 和错误断言仍会失败；等价 golden 和内联预期值照常运行。需要强制旧目录契约时，显式使用
`--reference=required`。`--reference=off` 只关闭目录预检，不跳过实际测试。

---

## 5 测试规范

### 提交检查与风格建议

默认 `pre-commit run --files <files...>` 执行基础检查及 Ruff 的语法/Pyflakes 检查（E9/F），
这些检查继续阻塞提交。`clang-format`、`ruff-format`、`codespell` 放在 manual stage，
使用只读参数输出排版和拼写建议，不改写源码，也不进入默认阻塞任务。

本地查看建议可运行 `python scripts/check_style.py --all-files`，或
`python scripts/check_style.py --filelist <filelist>`（接受 Git 的逐行文件名清单或 `git diff --name-only -z` 输出；保留文件名中的空格与引号）。
该命令保留非零退出码供人工查看；CI 在独立 `Style_Advisory` job 中通过
`.gitcode/scripts/run_style_advisory.sh` 以 `--advisory` 模式运行（输出风格问题后返回 0），
因此风格问题会显示在日志中但不阻断 PR。社区额外启用的
CodeCheck/SCA 及其后台配置继续由上游控制，本次没有关闭这些门禁。

### 5.1 功能正确性

至少覆盖以下场景：

- 小规模确定性样例
- 随机输入样例
- 边界条件：空输入、最小维度、极值、全零、重复最优候选
- 非法参数：空指针、shape 不合法、workspace 不足
- 与独立正确性基准的逐元素或逐指标对比（reference、golden 或解析预期值均可）

推荐输出指标：`max_abs_err`、`max_rel_err`、`mismatch_count`、`idx_diff_count`、`nan_count`。

### 5.2 精度阈值

不同算子按业务调整阈值，但必须在文档中明确。仓库已有参考阈值：

```
relative error < 1e-3  for force-like outputs
relative error < 1e-4  for energy-like outputs
relative error < 1e-6  for strict geometric/bond constraints
```

模型辨识、统计、评分类算子还需报告：

- 最优下标是否一致（`idx_diff_count=0`）
- 关键业务指标是否一致（`best_sse`、`best_k`、`score`、`metrics`）

### 5.3 构建测试

在仓根单独选择目标算子构建。以下示例要求已安装 CANN 和 GTest，且目标已注册 CTest 用例。`--ut=auto` 在缺少 GTest 时跳过 UT；`--ut=required` 不允许缺少 GTest。进入 CTest 阶段后，如果没有注册用例，脚本会报错。

```bash
bash build.sh md/mace_scatter_mul_add --test --ut=required -j2
```

### 5.4 Python 测试

Python 正确性测试可直接使用 NumPy/PyTorch、共享基准、golden 或内联预期值，无需复制一份
`reference/reference.py`。通过 `bash build.sh --reference-test <prefix>` 可按默认 auto 策略运行；
该策略只放宽文件组织方式，测试失败仍会阻塞。

```bash
python -m pytest <op>/tests/test_<op>.py -q
python -m compileall -q <op>
```

有公共 reference 时额外检查：

```bash
python -m compileall -q <parent>/common
```

### 5.5 C++ / ACL smoke

每个正式算子提供一个最小 smoke 程序，至少完成以下步骤：

1. `aclInit` → 2. `aclrtSetDevice` → 3. 创建 stream → 4. 分配 Device memory → 5. H2D → 6. 调用 Host API → 7. stream synchronize → 8. D2H → 9. 与 CPU 预期对比 → 10. 释放资源

源码直调通过不能替代安装后验证。安装版示例优先使用 `opp/test_aclnn_<算子名>.cpp`，否则使用
`examples/` 中的同名文件。核对动态库来自本次隔离安装目录；调用或同步失败、非预期 NaN/Inf、
数值超差或索引不一致时返回非零。前反向等多个公开入口需分别验证，不能只检查首元素或文件是否存在。

### 5.6 性能测试

性能材料按贡献阶段提供，不设全仓统一的加速比门槛：

- **新增功能或首次适配：**说明应用与工程价值，提供代表性输入规模的基本测量。暂缺测试环境时，明确写出未测项目与原因；可以提交功能贡献，但不能声称未验证的性能收益。
- **性能优化：**在相同硬件、软件版本、输入、dtype 和计时口径下报告修改前后的实测对比。只优化某段 kernel 时可重点报告该段，并说明是否验证端到端影响；不强制为所有优化额外实现一套 CPU 性能基线。
- **正式性能发布：**覆盖所声明的典型输入规模、计时口径和支持平台，提供可复现脚本与完整结果。不得将一个规模或一张卡上的结果泛化为未测范围的结论。

1.5 倍加速、持平或某些规模较慢都可如实报告；是否有贡献价值结合功能覆盖、部署适配和工程收益判断，
不以“至少 10 倍”等固定数字统一拦截。数值精度、正确性和实际测试失败的门禁保持原要求。

凡提供性能数据，必须写清：

- 所比较的基线与实现；使用 CPU 基线时注明线程数
- 实际测量的 kernel / event、端到端等计时口径，以及 H2D/D2H 是否计入
- 输入规模、dtype 和测试命令
- 设备型号、CANN 版本、SOC_VERSION、重复次数

以下计时口径按贡献目标选用，不要求每次提交都交齐；未测口径应注明，不能混用不同口径计算加速比：

| 口径 | 说明 |
|------|------|
| `kernel` / `event_compute` | 只统计 kernel 或核心 Device 计算 |
| `resident_e2e` | 输入已在 Device，统计 Device 侧 pipeline 和必要的最终 D2H |
| `cold_e2e` | 统计输入 H2D、计算、最终 D2H |
| `host_build_e2e` | 若 Host 需要构造 basis/索引/元数据，额外报告该成本 |

性能表推荐格式：

| 配置 | CPU baseline | NPU kernel | NPU resident e2e | NPU cold e2e | speedup | 精度 |
|------|--------------|------------|------------------|--------------|---------|------|
| `B=64,N=1024,M=256` | `x ms` | `x ms` | `x ms` | `x ms` | `x.x` | `idx_diff=0` |

禁止只写"性能提升明显"但不给环境、命令和数据。

---

## 6 PR 规范

### 6.1 标题前缀

| 前缀 | 用途 | 示例 |
|------|------|------|
| `feature:` | 新增算子或功能 | `feature: add PID basis GEMM fit operators` |
| `fix:` | 修复缺陷 | `fix: correct PME tiling overflow` |
| `docs:` | 文档补充 | `docs: add GAFF2 benchmark report` |
| `test:` | 测试补充 | `test: add SHAKE reference tests` |
| `benchmark:` | 性能基准 | `benchmark: add FOPDT batch rollout` |

### 6.2 PR 拆分原则

一个 PR 只做一个可评审主题：

- 一个独立算子
- 一个紧密相关的算子组（如 FOPDT/IPDT/SOPDT 三个同构模型辨识算子）
- 一次明确的 bug fix
- 一次明确的文档补充

禁止在同一 PR 中混入：正式算子和探索性算子、与主题无关的目录、大规模无关格式化、build 产物 / `__pycache__` / `.pyc` / 临时日志、未经说明的公共接口破坏性变更。

实验性方向满足以下条件后再进入正式 PR：功能正确、精度阈值明确且通过、性能材料符合第 5.6 节对应贡献阶段、性能或工程价值说得清楚、交付件齐全。

### 6.3 PR 描述模板

沿用[社区统一 PR 模板](.gitcode/PULL_REQUEST_TEMPLATE.md)。在“描述”中说明算法、公开 API、输入输出约束及兼容性。
在“如何测试”中按算子列出验证提交、环境、命令、独立基准、结果及第 5.6 节所需的性能材料。
联合验证须列出依赖 PR，不能将联合结果写成当前分支独立通过。已有 PR 可在评论中补充验证证据。

---

## 7 SCA 合规与许可证头

所有新增或实质修改的源代码、脚本和构建配置文件必须携带 CANN Open Software License Agreement Version 2.0 版权声明头，并通过 CI 流水线的 SCA 许可证合规扫描；不合规的 PR 将被拦截，无法合入。

### 7.1 版权头要求

所有新增或实质修改的源代码、脚本和构建配置文件必须包含 CANN Open Software License Agreement Version 2.0 版权声明头：

| 文件类型 | 版权头风格 |
|---------|-----------|
| `.cpp` / `.h` / `.hpp` | C/C++ 块注释 `/* ... */` |
| `.py` / `.sh` | 行注释 `# ...` |
| `CMakeLists.txt` | 行注释 `# ...` |

普通 Markdown 文档默认不强制添加版权头；若 CANN 上游模板、项目规范或 CI 检查有明确要求，则按对应要求执行。

### 7.2 SCA 检查

提交 PR 后 CI 流水线自动执行 SCA 扫描，确认 `unconfirmedFileNum` 为 0。如果引入了第三方代码或参考资料，必须在 PR 说明中注明来源和许可证。

遇到相似片段告警，核对来源、命中范围和许可证，附上基线差异及历史提交。疑似误报按社区流程提交审核；
不能通过删版权头、改变格式或关闭检查来替代合规确认。扫描任务执行成功不等于合规通过。

### 7.3 禁止提交的文件

以下文件不得进入版本管理：

- `build/` 目录及编译产物
- `__pycache__/`、`*.pyc`、`*.pyo`、`*.pyd`
- 临时日志文件、远端机器临时文件
- `PR-error/`（CI 错误日志目录）

---

## 8 安全编码要求

新算子的 Host 代码必须遵守以下安全编码要求。

### 8.1 64 位安全算术

所有涉及数组大小计算的乘法，先用 `static_cast` 将操作数提升到 `int64_t` 或 `size_t`，避免 `int32_t` 溢出：

```cpp
// 错误：int32 乘法可能溢出
int32_t sz = n_atoms * 3 * sizeof(float);

// 正确：64 位算术
int64_t sz = static_cast<int64_t>(n_atoms) * 3 * sizeof(float);
// 或
size_t sz = static_cast<size_t>(n_atoms) * 3 * sizeof(float);
```

典型溢出场景：`n_atoms * n_atoms * sizeof(int32_t)` 当 `n_atoms > 23170` 时溢出；`mesh_dim^3 * sizeof(float)` 当 `mesh_dim > 2150` 时溢出。

### 8.2 内存分配检查

所有 `malloc` / `aclrtMalloc` / `new` 调用后必须检查返回值，失败时释放已分配资源并返回错误码：

```cpp
// aclrtMalloc 检查
aclError ret = aclrtMalloc(&dev_ptr, sz, ACL_MEM_MALLOC_HUGE_FIRST);
if (ret != ACL_SUCCESS || dev_ptr == nullptr) {
    fprintf(stderr, "aclrtMalloc failed (ret=%d)\n", ret);
    // 释放已分配的内存
    return -1;
}

// malloc 检查
void* host_ptr = malloc(sz);
if (host_ptr == nullptr) {
    fprintf(stderr, "malloc failed\n");
    return -1;
}
```

推荐使用 `new (std::nothrow)` 替代抛异常的 `new[]`，分配失败时优雅返回而非崩溃。需 `#include <new>`。

### 8.3 缓冲区边界验证

所有接受外部 `n_atoms` / `mesh_dim` 等尺寸参数的函数，必须校验其与初始化时记录的值是否一致，防止越界访问：

```cpp
int SetCharges(int n_atoms, const float* charges) {
    if (n_atoms != n_atoms_) {
        fprintf(stderr, "n_atoms mismatch: got %d, expected %d\n", n_atoms, n_atoms_);
        return -1;
    }
    // ...
}
```

输入参数还需校验合法性（正数、不超过安全上限）：

```cpp
if (n_atoms <= 0 || n_atoms > 65535) {
    fprintf(stderr, "invalid n_atoms=%d\n", n_atoms);
    return -1;
}
```

### 8.4 修复注释约定

每处安全修复添加 `CWE-xxx fix:` 注释说明修复原因，便于代码审查和后续追溯。

---

### 8.5 设备侧自查

- 核对 Host 和 Kernel 的 Tiling 字段顺序、类型、对齐和大小。检查工作区容量、系统保留区和异步复用时机。
- 按真实生产者和消费者核对 Scalar、Vector、MTE2、MTE3 同步；覆盖跨核相邻写回、非对齐尾块和单缓冲连续复用。
- 检查源码和打包工程两种目录的头文件、入口与链接路径。声明依赖生成步骤的文件及其来源。
- 复用公共校验和数据搬运逻辑。自审建议：每行不超过 120 字符，函数有效行数不超过 50，圈复杂度不超过 20。
  这些是自查参考值，实际阻断规则以社区配置为准。

## 9 Commit 规范

### 9.1 消息格式

```
<type>: <简短描述>

<可选的详细说明，每行不超过 72 字符>
```

常用 type：`feature`、`fix`、`docs`、`test`、`benchmark`。

### 9.2 多 commit PR

如果一个 PR 包含多个 commit，每个 commit 应描述一个逻辑独立的变更。合并时维护者可能选择 squash 或保留多 commit，取决于变更结构。

### 9.3 Co-author

使用 AI 辅助工具生成代码时，在 commit message 中添加 Co-authored-by 标注实际人类作者。所有 commit 的 author/committer 邮箱必须通过 CLA 检查。

---

## 10 环境要求

| 项目 | 要求 |
|------|------|
| CANN | ≥ 7.0 |
| 硬件 | Atlas A2 / A3 训练或推理卡 |
| CMake | ≥ 3.16 |
| SOC_VERSION | `Ascend910B1` 或 `Ascend910B3`（视测试环境而定） |
| Python | ≥ 3.8（用于 reference 和集成测试） |
| C++ 标准 | C++11 及以上 |

---

## 11 合入前检查清单

提交 PR 前逐项确认：

- [ ] PR 主题单一，没有混入探索性目录或无关改动
- [ ] 目录结构符合仓库习惯（参见第 3 节）
- [ ] `op_host/` 和 `op_kernel/` 均已提供
- [ ] 正式 Ascend C 原型与接口一致，未扩大豁免；算子清单、族入口及首页已同步
- [ ] 常规构建实际编译目标，CTest 有真实断言；已提供严格打包、隔离安装及设备验证回执
- [ ] 已注明测试提交、依赖 PR、各阶段跳过或未测原因，并在启用前补齐验证
- [ ] 已提供独立正确性基准，并在 README 说明来源、位置与验证命令（不限定 `reference/`）
- [ ] 已提供 Python correctness 测试
- [ ] 已提供 ACL smoke 示例
- [ ] 已按第 5.6 节的贡献阶段提供性能材料，或明确写出缺少测试环境等未测原因
- [ ] README 已覆盖算法、API、精度阈值和验证说明，或链接到相应文档（不要求拆成多份文件）
- [ ] 所有源文件包含 CANN OSL v2.0 版权声明头
- [ ] Host 代码遵循安全编码要求（64 位算术、分配检查、边界验证）
- [ ] 已运行 `git diff --check`
- [ ] 已运行 Python 测试或说明未运行原因
- [ ] 已运行 CMake 构建或说明未运行原因
- [ ] 已运行 NPU smoke / benchmark 或说明未运行原因
- [ ] PR 描述列出测试命令和结果
- [ ] 如报告性能数据，已写清比较基线、实际计时口径、输入规模、dtype 和复现命令
- [ ] commit author/committer 姓名、邮箱与 CLA 信息一致
- [ ] PR 中没有 `build/`、`__pycache__/`、`*.pyc`、临时日志

---

## 12 模板与参考资源

### 12.1 仓库内模板

| 模板 | 路径 | 说明 |
|------|------|------|
| 算子示例 | `template/operator_example.md` | 目录结构、Host/Kernel 代码框架、构建配置 |
| 算法说明 | `template/algorithm.md` | 算法原理、NPU 实现、精度与性能分析 |
| 参考文献 | `template/references.md` | 分类整理基础理论、硬件实现、领域应用 |
| 测试架构 | `template/test_architecture.md` | C++ UT、Python 集成测试、性能基准规范 |

### 12.2 CANN 官方参考仓库

学习 Ascend C 算子开发时，可 clone 以下仓库到本地 `Reference/` 目录（已加入 `.gitignore`，不纳入版本管理）：

| 仓库 | 说明 |
|------|------|
| [opbase](https://gitcode.com/cann/opbase) | Ascend C 算子开发基础库 |
| [ops-math](https://gitcode.com/cann/ops-math) | 数学运算算子库 |
| [ops-blas](https://gitcode.com/cann/ops-blas) | BLAS 线性代数算子库 |
| [ops-fft](https://gitcode.com/cann/ops-fft) | 傅里叶变换算子库 |
| [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub) | CANN 学习中心 |
| [oam-tools](https://gitcode.com/cann/oam-tools) | 算子开发调试与性能分析工具 |
| [ops-test-kit](https://gitcode.com/cann/ops-test-kit) | 算子测试套件 |
| [cann-samples](https://gitcode.com/cann/cann-samples) | Ascend C 算子开发完整示例集 |

### 12.3 参考链接

- GitCode PR 帮助文档：https://docs.gitcode.com/docs/help/home/org_project/pullrequests/
- CANN CLA 签署指南：https://gitcode.com/cann/infrastructure/blob/main/docs/cla/cla%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md
- CANN community 仓库：https://gitcode.com/cann/community
- 本仓库讨论区：https://gitcode.com/cann/mat-chem-sim-pred/discussions

---

## 13 维护团队

仓库设 Maintainer / Committer 两级角色，完整成员名单、各参与方分工、角色职责与合入流程统一维护在 [MAINTAINERS.md](MAINTAINERS.md)，本节不再重复列出。

如有疑问，按场景选择沟通渠道：

- **[Issue](https://gitcode.com/cann/mat-chem-sim-pred/issues)** — 报告 bug、提出功能请求、反馈具体代码问题
- **[Discussions](https://gitcode.com/cann/mat-chem-sim-pred/discussions)** — 提问交流、想法探讨、方案讨论
- **PR 评论区** — 在相关 PR 中 @Maintainer，处理该 PR 范围内的问题
