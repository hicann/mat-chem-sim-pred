# 算子标准化与治理

新算子按以下标准交付，存量算子按族分批补齐缺失项。新增或恢复常规 Ascend C 算子，另见[准入与证据要求](../../../CONTRIBUTING.md#新增算子准入)。

## 1. 正规算子的六条硬标准

一个算子只有同时满足以下六条，才算“可交付”：

| # | 标准 | 检查方式 |
|---|---|---|
| S1 | 有 `msopgen/*.json`（ascendc）或 `op.yaml` + `pyproject.toml`（pypto） | `tests/ut/test_repo_layout.py` R7 / PyPTO 契约 |
| S2 | Ascend C 有 `op_host/`、`op_kernel/`，PyPTO 有可执行的构建命令 | 在仓根 `bash build.sh <族>/<算子>` |
| S3 | 有 `tests/`，且测试有真实断言 | UT stage / 人工评审 |
| S4 | 有独立正确性基准：reference、共享实现、golden 或测试内解析预期值，不限定目录 | 测试实际断言 + 人工评审 |
| S5 | Ascend C 严格产包、隔离安装并验证设备输出；PyPTO 产生 wheel 或 sdist | Ascend C 核对[安装及设备回执](operator_package.md)；PyPTO 核对构建产物 |
| S6 | 声明支持的 SOC | `MATCHEM_SOCS` + 包内 kernel |

目录规则的存量例外由 `tests/ut/test_repo_layout.py` 的 `BASELINE` 记录；例外只能缩小，不能新增。
R5 不再以固定 `reference/` 目录作为门禁。Python 参考测试默认 auto，真实测试失败仍会拦截；
显式 `--reference=required` 可继续强制旧布局。算法、API 和验证说明可合并到 README，无需重复拆文档。

## 2. 当前基线

| 指标 | 数值 |
|---|---|
| 算子目录与常规构建范围 | 见[算子清单](../op_list.md) |
| 包含 `msopgen/*.json` 的算子目录 | 81（分子模拟 13、时序 33、图学习 18、几何 5、PID 12） |
| 已纳入常规构建且包含 `msopgen/*.json` 的算子 | 63（按目录计数，同一目录的前反向接口只计一次） |
| 本页记录的打包、安装和实机调用实例 | `fused_rfft_spectral_filter`，Ascend910B1 目标，见第 6 节 |

此前在 A2 单卡（910B3，CANN 9.0.0）上，以 `Ascend910B1` 为目标、`tf` 为生成模板，对 58 个既有常规目录逐项打包、隔离安装并执行 ACLNN 示例。该结果只覆盖示例输入与当前环境，不代表新增 MatterGen 模块、全量模型或其他芯片的验证结果。

- 新算子按 S1–S6 评估交付条件。R7 检查纳入构建的算子是否具备 `msopgen` 原型；
- 存量算子：按族分批补，例外表逐批缩短；
- CI：先跑编译/UT，打包用手动流水线验证，不阻塞 PR。

## 3. 分批治理

按“离标准最近”的顺序推进：

| 批次 | 范围 | 现状 | 主要工作 | 完成判据 |
|---|---|---|---|---|
| B0 | 基础设施 | 打包脚本、SOC 清单、R7 | 真机跑通一个 `.run` | `fused_rfft_spectral_filter` 可安装、可调用 |
| B1 | `time_series/` | 33 个目录有原型 | 补齐剩余原型和测试 | 原型覆盖本族，至少 3 个有断言 UT |
| B2a | `graph/` | 18 个常规目录有原型 | 补暂缓目录、扩展模型测试 | 原型覆盖本族，UT 覆盖图学习算子 |
| B2b | `geometry/` 6 个 | 5 个常规目录有原型 | 补 GemNet、扩展模型测试 | 6/6 有 JSON，UT 覆盖几何类 |
| B3 | `pid/` 12 个 | 12 个均有原型和参考测试 | 扩展边界输入和多芯片验证 | 12/12 有 JSON |
| B4 | `md/` + `pde/` | `md/` 13 个目录有原型，`pde/` 暂无 | 核查 MACE/MatterGen 前后向接口，补原型和测试基准 | 两个算子族满足 S1–S5 |

每批的退出条件一致：

1. 该族所有算子出现在 `msopgen` 覆盖列表；
2. `--package-require-all --shard` 能对该族打包；
3. 至少一个算子有真实断言的 UT，并在 UT stage 跑过；
4. 从 `tests/ut/test_repo_layout.py` 的 `BASELINE` 删除已补齐的例外条目。

## 4. CI 门禁的翻转顺序

当前 PR 门禁在 ARM 上执行 `--build-only`，在 x86 上执行 `--reference-test --reference=auto`，
并在 ARM 的 UT 阶段执行 `--test --ut=auto`。仅在环境提供 GTest 时执行 Ascend C 单测。
OPP 打包走第 6 节的独立手动流程。

计划在 B1 完成后为 UT 镜像补齐 GTest，再将 UT 切换到 `--ut=required`，
并验证时序算子的 PR 产包流程。

B2/B3 完成后，计划由 Compile 阶段产包并上传 OBS，UT 下载包后安装并运行 ctest，
再对 master 或标签运行最小真机用例。

新增门禁先检查变更路径，再逐步扩展到全仓。

## 5. 新算子的提交前检查

```bash
# 1. 目录与原型
op=time_series/fused_rfft_spectral_filter
ls "$op"/msopgen/*.json "$op"/op_host "$op"/op_kernel

# 2. 构建与 UT
MATCHEM_REQUIRE_CANN=1 bash build.sh "$op" --test --ut=required

# 3. 打包（有 CANN 的 ARM 环境）
bash build.sh --package --package-require-all --framework=aclnn --soc=Ascend910B1 "$op"

# 4. 契约棘轮
python3 -m pytest tests/ut -q
```

R7 失败说明新算子没有 `msopgen/*.json`；不要把它加进例外表，补原型定义。


## 6. OPP 打包与安装验证

在 Actions 中手动运行 `opp-package_mat-chem-sim-pred`。默认以 `Ascend910B1` 和 `aclnn` 打包 `fused_rfft_spectral_filter`。`ops` 接受空格分隔的算子名或仓库内路径。留空 `device` 时，流水线只验证每个 `.run` 的隔离安装和二进制产物。具备 NPU 的 Runner 可以为 `fused_rfft_spectral_filter` 填写逻辑设备号，执行该算子的 ACLNN 数值验证。

在具备 CANN 和 Ascend 910B 的 ARM 环境中，从仓库根目录运行：

```bash
bash build.sh --package --package-require-all --soc=Ascend910B1 \
  --framework=aclnn --package-out=build_out/opp --ops=fused_rfft_spectral_filter
bash scripts/verify_opp_package.sh build_out/opp build_out/opp_install 0
```

将 `0` 替换为本机逻辑设备号。安装目录需为新路径。示例链接本次 `.run` 安装得到的 `libcust_opapi.so`，并通过该包的 `ASCEND_CUSTOM_OPP_PATH` 加载内核。`verification.tsv` 记录包的 SHA-256、安装结果和 smoke 状态，执行 smoke 时同时保留其数值日志。

流水线用 OIDC 上传归档，按目标 SOC、源码提交和运行编号区分制品。归档包含 `.run`、`manifest.json`、`source_commit` 和验证记录。当前实机验证覆盖 Ascend910B1 目标包在 910B3 上运行，最大绝对误差为 `7.45e-7`，原示例阈值为 `1e-4`。其它 SOC 需分别验证工具链、安装和实机调用。
