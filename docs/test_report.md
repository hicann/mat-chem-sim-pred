<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# 验证记录

## 当前交付范围（safe4，2026-12-28）

当前正式提交范围已调整为 4 个公开算子：reorder、sorted-csr-triplet-enumerate、ragged-dense-scatter、gather-ragged-dense。`mattergen_get_triplets` 已移除，因为其自建 CSR 的组内顺序不保证与原生下游浮点归约位级一致，不属于当前位级无损 safe 路径。

当前目录与清单口径为全仓 **93/62/31**、`md` **18/11/7**。移除后已执行以下实际检查：

- `bash build.sh --list`：发现 **62** 个常规构建算子，包含当前 4 个 MatterGen 工程，不再包含 get-triplets。
- 全仓目录契约：**65 passed, 6 skipped**（隔离 Python 3.12 测试环境）。
- 4 个工程均在仓外完成独立 CANN 构建，并运行默认 CTest：reorder **2/2**、sorted CSR **2/2**、ragged **1/1**、gather **1/1**，全部通过。

移除后未重新执行 OPP 打包、隔离安装或 NPU 实机验证，也未运行需要 PyTorch/torch_npu 的额外 Python/Torch 用例。因此，不能将下文的历史 `packed=5` 等记录表述为本次 safe4 验收通过。

## 历史 safe5 验证范围与环境（2026-12-23—24）

以下内容为当时 5 个正式算子的完整历史验证，保留用于追溯，不属于当前 safe4 的公开算子清单。其中 get-triplets 已移除；其余 4 项也未在移除后重新执行同等范围验证。

- 目标仓库：`https://gitcode.com/cann/mat-chem-sim-pred`，目标分支 `master`。
- 本地同步基线：`f328d1ab8b5546af8f11ec5183351aa2cde7dcf9`。
- CANN：8.5.2；驱动/npu-smi：25.5.1；架构：Linux aarch64；构建、打包和运行时 SOC：`Ascend910_9392`，已登记为 `MATCHEM_SOCS` 的 `910_93|Ascend910_9392|master`。
- Python：3.11.18；PyTorch 2.10.0+cpu；torch-npu 2.10.0.post4；NumPy 1.26.4；pytest 9.2.0；CMake/CTest 4.5.1。
- 公开算子：reorder、get-triplets、sorted-csr-triplet-enumerate、ragged-dense-scatter、gather-ragged-dense。内部 prep/write、zero/copy/gather-copy 不单独登记。

本轮根据最新 `CONTRIBUTING.md` 补充了 Torch 构建共同依赖、三个图算子的非空张量地址校验、device 分配与 tiling 容量防护、reorder 全输出位级 smoke、五条合成输入性能入口，以及最新清单和 reference/应用场景文档；根据 `operator_standard.md` 进一步完成实际 SOC 登记、aclnn 打包、二进制注册资源与全部 device kernel 的安装验证。

## 历史 safe5 验证矩阵

| 项目 | 结果 | 说明 |
| --- | --- | --- |
| 最新基线算子发现 | 通过 | `bash build.sh --list` 发现 **63** 个常规构建算子，包含全部五个 MatterGen 目录 |
| 清单与族入口 | 通过 | `docs/zh/op_list.md`、根 README、`md/README.md` 同步为全仓 **94/63/31**、`md` **19/12/7** |
| 正式 Host/kernel 构建 | 通过 | 最终格式化源码清理后全量重建，五项均 `1 succeeded, 0 failed` |
| CTest | 通过 | 三个图算子各 **2/2**，ragged **2/2**，gather **1/1**；`--ut=required` 未跳过 UT |
| 独立 Python golden | 通过 | 三个图算子各 **4 passed**；ragged **16 passed**；gather CPU **10 passed, 10 skipped** |
| 完整 OPP 打包 | 通过 | 最终包 `packed=5 skipped=0`；manifest 为 `framework=aclnn`、`soc=Ascend910_9392` |
| SOC 与包内 kernel | 通过 | `MATCHEM_SOCS` 含 `910_93\|Ascend910_9392\|master`；每包含三个非空 `ascend910_93` public/internal kernel |
| 隔离安装与公开 ACLNN smoke | 通过 | 五包均在全新目录安装并重新编译 smoke，真机结果全部通过 |
| 空地址与全输出断言 | 通过 | 三个图算子拒绝非空张量空地址；reorder 的 cell/vector 正常输出通过位比较 |
| 公开符号与安装头文件 | 通过 | 每库仅两个公开 ACLNN 函数，每包仅一个对应公开头 |
| Torch 原接口回归 | 通过 | 五条扩展均从最终源码重建；三个图算子重复调用 20 次，ragged smoke 通过，gather **20 passed** |
| 代表性基本性能测量 | 通过 | 五个合成输入先对拍再计时；结果与口径见 `md/mattergen_benchmark.md` |
| Python 语法 | 通过 | **16** 个变更 Python 文件 `compileall` 无失败，生成缓存已清理 |
| 默认 pre-commit | 通过 | 仅对本次变更文件运行 |
| clang-format / ruff-format / codespell | 通过 | manual-stage，仅对本次变更文件运行 |
| `git diff --check` | 通过 | 最终变更无空白错误 |
| staging 交付检查 | 通过 | 五目录、单 JSON、链接、公开导出声明及禁入产物检查通过 |
| 全仓 `tests/ut` | **68 passed, 3 skipped** | 包含新增的 aclnn 构建顺序、二进制注册、kernel 安装和 SOC 清单契约 |

## 正式构建与 CTest

本机 GTest 位于独立临时安装前缀，通过 `PKG_CONFIG_PATH` 和 `CMAKE_PREFIX_PATH` 提供给构建脚本，没有将 UT 降为跳过。主要命令为：

```bash
ops=(
  mattergen_reorder_symmetric_edges
  mattergen_get_triplets
  mattergen_sorted_csr_triplet_enumerate
  mattergen_ragged_dense_scatter
  mattergen_gather_ragged_dense
)
export PKG_CONFIG_PATH=/tmp/mace-gtest.c6z3cL/install/lib64/pkgconfig
export CMAKE_PREFIX_PATH=/tmp/mace-gtest.c6z3cL/install

# --clean 是独立清理动作；清理后再次调用构建命令。
for op in "${ops[@]}"; do
  MATCHEM_REQUIRE_CANN=1 bash build.sh --clean "md/$op" --soc=Ascend910_9392
done
for op in "${ops[@]}"; do
  MATCHEM_REQUIRE_CANN=1 bash build.sh "md/$op" \
    --soc=Ascend910_9392 --test --ut=required -j2
done
```

最终结果：

- reorder/get-triplets/sorted-csr-triplet-enumerate：各 `100% tests passed out of 2`。
- ragged：`100% tests passed out of 2`，包含 C++ CPU reference 和 Python golden。
- gather：`100% tests passed out of 1`。

一次增量复验在 reorder 的旧 kernel 对象上报 `unknown file type`；按上述方式清理后，五个最终目录均全量构建成功。该增量问题不计为数值失败，也没有用旧对象替代最终构建。

三个同名 `tests/test_golden.py` 合并到同一 pytest 进程会发生模块名冲突，因此 Python golden 按算子独立进程运行；最终各项均通过。Torch/NPU 测试前加载 CANN `set_env.sh`，解决 `libhccl.so` 动态库路径。

## 最终 OPP、隔离安装与 ACLNN

最终格式化源码使用以下打包入口，输出位于仓外：

```bash
MATCHEM_REQUIRE_CANN=1 bash build.sh \
  --package --package-require-all --framework=aclnn --soc=Ascend910_9392 \
  --package-out=/tmp/mattergen-standard-verified-opp-rename-f328d1ab \
  md/mattergen_reorder_symmetric_edges \
  md/mattergen_get_triplets \
  md/mattergen_sorted_csr_triplet_enumerate \
  md/mattergen_ragged_dense_scatter \
  md/mattergen_gather_ragged_dense

ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=2 \
  bash scripts/verify_opp_package.sh \
  /tmp/mattergen-standard-verified-opp-rename-f328d1ab \
  /tmp/mattergen-standard-verified-opp-install-rename-f328d1ab 0
```

结果：`packed=5 skipped=0`，manifest 为 `framework=aclnn`、`soc=Ascend910_9392`、`count=5`；五行 verification 记录均为 `install=passed`、`smoke=passed`。每包均确认三个非空 `ascend910_93` public/internal kernel，S5/S6 使用的不再是早期默认 `tf` 或 Host-only 探针包。

本机 CANN 普通构建不接受通用 `Ascend910C`，因此在保留原有 910B/910C/950 项的同时，将实际 `910_93|Ascend910_9392|master` 加入 `MATCHEM_SOCS`，最终包直接使用该已登记目标。

aclnn 模板与 tf 的构建差异也已适配：五个 kernel CMake 保留 tf 自动入口，并为 aclnn 显式编译和安装全部 public/internal kernel；五个 Host CMake 增加 `ACLNN_WITH_BINARY`、生成资源路径和 `ascend_kernels` 链接依赖。公共 `scripts/package_opp.sh` 按 configure → `op_kernel_pack` → install → package 执行，仅在临时目录复用同 JSON 生成的 CANN tf CPack/安装脚本骨架，实际实现和 manifest 仍为 aclnn。新增的仓库契约测试固定上述构建顺序、注册依赖和安装路径。

- reorder/get-triplets/sorted-csr-triplet-enumerate 分别输出对应 `ACLNN smoke PASSED`。
- ragged 输出 `max_abs_err=0 max_rel_err=0 mismatch_count=0 nan_count=0`。
- gather 的 sparse、empty-T、empty-E、empty-K、full-density、UB-row-boundary 六组均为 `bit_exact=1`。
- 三个图算子的非空输入/输出空地址均在查询阶段拒绝；零元素张量仍按空输入契约处理。
- reorder 的公开 ACLNN 正常路径对全部有效输出做检查，包括 `cellOffsetsOut`、`edgeVectorOut` 及 signed zero 的位比较。
- 对每个安装库的 `nm -D` 结果按符号版本归一化后，仅含对应 `aclnn<Op>` 与 `aclnn<Op>GetWorkspaceSize`；安装 include 目录仅含对应公开头。

OPP `.run`、安装目录、smoke 可执行文件和日志均位于 `/tmp`，不属于上传文件。

## Torch 正确性与性能

五条 Torch integration 均使用 `MATTERGEN_BUILD_TORCH=ON` 从最终源码重建，共同依赖 `cmake/MattergenTorchExtension.cmake` 已纳入目标变更集。默认 correctness 入口结果：

- `PASS: reorder bit-exact deterministic/random/empty/noncontiguous/errors/repeats=20`
- `PASS: get-triplets stable-order/random/empty/noncontiguous/errors/repeats=20; reduction order not guaranteed`
- `PASS: sorted-csr-triplet-enumerate exact-order/random/empty/noncontiguous/errors/repeats=20`
- `MattergenRaggedDenseScatter Torch NPU smoke PASSED`
- gather：**20 passed**

五个 `--perf` 入口均先执行独立 golden 对拍，再以 `warmup=5`、`iterations=20` 测量 `resident_e2e`。本轮结果：

| 接口 | 代表规模 | 平均时间 |
| --- | --- | ---: |
| reorder | `E=4096, images=64` | **0.7955 ms/call** |
| get-triplets | `E=2048, num_atoms=64` | **2.2185 ms/call** |
| sorted-csr-triplet-enumerate | `q_count=2048, rows=64` | **2.3887 ms/call** |
| ragged | `T=2048, E=64, K=32, C=64`，FP32 | **0.06870 ms/call** |
| gather | `T=2048, E=64, K=32, C=64`，FP32 | **0.07763 ms/call** |

完整环境、计时边界、JSON 字段和仓外复现命令见 `md/mattergen_benchmark.md`。这些数据仅属于当前 Torch direct 代表用例，不是公开 ACLNN/OPP 性能，也不构成新加速比。性能测量使用 `f896c448` 加本 MatterGen 源文件；当前 `f328d1ab` 上游增量未修改这些目录或性能入口。sorted-csr-triplet-enumerate 在命名调整后于 2026-12-24 复测，其余四项保留 2026-12-23 的实测结果。

## 全仓目录契约

执行：

```bash
python -I -B -m pytest -p no:cacheprovider tests/ut -q
```

最新 `f328d1ab` 基线加本变更集的结果为 **68 passed, 3 skipped**。五个 MatterGen 的 msopgen、README、目录和清单检查均通过；新增 `910_93` SOC 登记及两项 aclnn 打包契约测试后再次执行，结果相同。新增测试固定 kernel → install → package 顺序、二进制注册资源和五个算子的 kernel 安装规则。上游此版本已补充 `time_series/mpc_box_projected_rollout_fused` 的 msopgen，上一轮基线失败不再存在。本变更没有向契约 baseline 添加例外，也没有通过 deselect 隐藏失败。

## 格式、静态检查与清理

- 16 个变更 Python 文件 `compileall`：无失败，生成缓存已清理。
- 默认 pre-commit：trailing-whitespace、end-of-file、JSON、大文件、merge-conflict、private-key 和 Ruff 均通过。
- manual-stage：clang-format、ruff-format、codespell 均通过。
- `git diff --check`：通过。
- `scripts/check_contribution.py`：通过；该脚本仅属于 staging-local 检查，不假定目标仓已存在同名脚本。
- 五个 staging 算子目录与目标仓对应目录逐文件一致；构建目录、`.so`、`.run`、`__pycache__` 和 `.pytest_cache` 已清理。

本报告只声明本次变更文件的检查通过，不声明全仓 `pre-commit run --all-files` 通过。

## 未验证与贡献边界

- 数值、安装和性能验证仅覆盖 CANN 8.5.2、`Ascend910_9392`；其他 SOC 未验证。
- 五个公开 OpDef 图模式均明确不支持；ACLNN eager smoke 不能推断为图模式通过。
- ragged 的正式 ACLNN/OPP 当前仅 FP32；FP16/BF16 只属于已实测的 Torch direct。
- 非连续 Torch 输入已验证物化；直接 ACLNN 的非连续输入仍按公开契约拒绝。
- 已完成 Torch direct 基本测量，但未单独测量公开 ACLNN/OPP 性能或端到端 MatterGen 性能，不声明新加速比。
- 上游 CodeCheck、SCA、Compile、CI、CLA 和评审状态需在提交后分别确认；本地静态许可证头检查不等于上游 SCA 通过。
