# 快速入门

以下命令均在仓库根目录用 Bash 执行。先按[算子清单](op_list.md)确认构建状态；算法、API 与性能数据见各算子目录的 `README.md` 或 `docs/`。

准备提交新算子？按[贡献指南](../../CONTRIBUTING.md#新增算子准入)第 2.4 节从仓根执行严格构建、隔离安装和设备验证。
只想试用已有算子时，可按下文逐步选择所需环境。

## 1. 环境

| 依赖 | 要求 | 用途 |
|---|---|---|
| CANN Toolkit | 含 Ascend C 编译链（版本以 CI 镜像为准） | 编译算子、跑 NPU 用例 |
| Python | 3.9+ | 参考实现、pytest |
| CMake | >= 3.16 | 从仓根配置单算子或聚合工程 |
| 编译器 | 支持 C++17 | Host 侧 |
| GTest | 可选 | C++ UT；缺失时自动跳过 |

安装与 `set_env.sh` 的细节见 [install/quick_install.md](install/quick_install.md)。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 2. 不需要 CANN 就能跑的检查

```bash
# 算子发现（读 cmake/variables.cmake，不调 cmake）
bash build.sh --list

# 公共层配置；仓库级契约测试（含 CLI、工具链探测、目录、打包、参考策略与风格策略）
cmake -S . -B build/common-only -DMATCHEM_BUILD_OPS=OFF
python3 -m pytest tests/ut -q

# Python 参考实现
bash build.sh --python experimental/small_data
```

`--list` 分列常规构建算子、独立 Python 项目、暂缓构建算子。`--backend=ascendc` 或 `--backend=pypto` 只过滤第一组。发现算子不代表已经编译或测试。

## 3. 编译单个算子

```bash
MATCHEM_REQUIRE_CANN=1 bash build.sh pid/pid_fopdt_basis_gemm_fit
bash build.sh --ops=pid_fopdt_basis_gemm_fit,selective_scan_1d -j8
bash build.sh --soc=Ascend910B3 geometry/dimenet_triplet_angle_fused
```

位置参数写完整的 `<族>/<算子>` 路径；短名称用 `--ops=`，多个名称用逗号分隔。默认 `Release`、`Ascend910B1`。脚本从仓根配置，构建树位于 `build/<族>/<算子>/`，具体目标在该树的相应子目录下。未找到 CANN 时，本地默认只配置并输出 `[SKIP]`，即使退出码为 0 也不代表已编译。像 CI 一样设置 `MATCHEM_REQUIRE_CANN=1` 可让缺失工具链直接报错。

手动配置同一算子及清理示例：

```bash
op=pid/pid_fopdt_basis_gemm_fit
MATCHEM_REQUIRE_CANN=1 cmake -S . -B "build/$op" -DMATCHEM_OP="$op" \
  -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B1 -DBUILD_TESTS=OFF
cmake --build "build/$op" -j 8
# 按需清理单个算子；清理全部常规算子用 --clean --all
bash build.sh --clean "$op"
```

## 4. 跑测试

```bash
# 编译 + ctest（需要 GTest；没有则只编译）
MATCHEM_REQUIRE_CANN=1 bash build.sh --ops=fused_rfft_spectral_filter --test

# 只编译，不跑 ctest
bash build.sh pid/pid_fopdt_basis_gemm_fit --build-only

# 参考实现（CPU / pytest）
bash build.sh --reference-test pid/pid_fopdt_basis_gemm_fit
```

`--reference-test` 遍历常规算子，在匹配且含 `tests/` 的目录内运行 `pytest tests`。首个位置参数是路径前缀，可写 `pid/,time_series/`；不传前缀和文件清单时检查全部常规算子。默认 `--reference=auto`，由 `pytest` 解析实际依赖，不强制固定 `reference/` 目录；
如需强制校验旧布局（要求存在 `reference/reference.py` 或 `reference/__init__.py`），可显式传入 `--reference=required`（缺失会打印 `[REF-MISSING]` 并以非零退出）；`--reference=off` 跳过前置目录检查。

## 5. 增量门禁（CI 同款）

[PR 工作流](../../.gitcode/workflows/mat-chem-sim-pred_actions.yml) 用 `pr_filelist.txt` 驱动 `build.sh -f`。以下分片示例只跑第一半，第二半改用 `--shard=2/2`。本地生成的清单只含已提交差异，实际 CI 以流水线提供的清单为准。

```bash
# 生成文件清单（与 CI 的 get-pr 同口径）
git diff --name-only origin/master...HEAD > pr_filelist.txt

# 只构建受影响的算子（默认 UT 自动、reference 自动）
bash build.sh -f pr_filelist.txt --test

# Compile（CI stage2 同款）：只编受影响算子
MATCHEM_REQUIRE_CANN=1 bash build.sh -f pr_filelist.txt --build-only --shard=1/2

# ReferenceTest（CI stage_reference 同款）：CPU 参考测试
MATCHEM_REQUIRE_CANN=0 bash build.sh --reference-test --reference=auto -f pr_filelist.txt

# UT（CI stage3 同款）：ARM 编译 + ctest，分片
MATCHEM_REQUIRE_CANN=1 bash build.sh -f pr_filelist.txt --test --shard=1/2 --ut=auto

# 本地可选：聚合运行受影响的 Python 项目与参考测试（非上述 ReferenceTest 命令）
bash build.sh -f pr_filelist.txt --python-tests --reference=auto

# 发布前严格门禁：缺 GTest、缺旧式 reference 目录直接失败
MATCHEM_REQUIRE_CANN=1 bash build.sh -f pr_filelist.txt --test --ut=required
bash build.sh -f pr_filelist.txt --reference-test --reference=required

# 纯文档 PR：直接短路，不编译
bash build.sh -f pr_filelist.txt
```

规则：

- 文件清单全是 `.md` → 默认编译阶段直接退出 0，并写 `build_out/skip_build.run`。`--python-tests` 也会跳过；独立 `--reference-test` 不走这条短路，算子内文档仍可能触发参考测试。
- 已存在的 `<族>/common/` 或 `graph/`、`geometry/` 根下的直接非 Markdown 文件变更，会选中全部常规算子；可用 `--scope=pid/,time_series/` 缩小增量构建范围。顶层 `common/` 不在默认共享列表中，按需用 `--common-dirs=` 指定完整的空格分隔列表（替换默认值）。
- `cmake/` 或顶层 `CMakeLists.txt` 变更 → 视为全量受影响（`MATCHEM_GLOBAL_BUILD_PATHS`）。
- 未匹配到受影响的算子时，退出码为 0。参考实现检查方式见第 4 节。
- `--test` 下，`--ut=auto` 在缺 GTest 时跳过 UT；`required` 缺 GTest 直接失败；`off` 传入 `BUILD_TESTS=OFF` 并跳过 ctest。启用测试时先用 `ctest -N` 检查注册数，零用例即失败。查看 `[TEST]` 与 ctest 汇总确认实际执行。
- `--shard=i/N` 按受影响算子列表取模分片；workflow 只决定并发度，新增族不用改 workflow。

## 6. 新增算子

1. 在 `cmake/variables.cmake` 已登记的族目录下建算子目录（小写下划线）；
2. Ascend C 正式算子至少包含 `CMakeLists.txt`、`README.md`、`op_host/`、`op_kernel/`、`examples/`、`tests/`，且纳入构建的算子需具备 `msopgen/*.json`（正确性基准不限 `reference/` 路径，说明文档可集中在 `README.md`）；
3. `bash build.sh --list` 应能发现它，`python -m pytest tests/ut -q` 应通过；
4. 不需要改 `build.sh`、顶层 `CMakeLists.txt` 或 CI 工作流。

目录细节见 [appendix/dir_structure.md](appendix/dir_structure.md)，交付要求见 [CONTRIBUTING.md](../../CONTRIBUTING.md)。

## 7. 打包与安装验证

编译不等于产出可安装包。在具备 CANN 和 msopgen 的 ARM 环境中，按[算子包说明](appendix/operator_package.md)打包。安装目录必须尚不存在；有 NPU 时可在验证命令末尾追加逻辑设备号执行 smoke。

```bash
bash build.sh --package --package-require-all --framework=aclnn \
  --soc=Ascend910B1 --ops=fused_rfft_spectral_filter
bash scripts/verify_opp_package.sh build_out/opp build_out/opp_install
```

## 8. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `cmake: command not found` | 未装 CMake | `bash install_deps.sh` 或自行安装 >= 3.16 |
| `Cannot find ascendc_kernel_cmake` | 未 source CANN 环境 | `source .../set_env.sh`，或设 `ASCEND_CANN_PACKAGE_PATH` |
| `[WARN] GTest not found` | 镜像无 GTest | 只编译不跑 UT，或在带 GTest 的镜像内运行 |
| `[REF-MISSING]` | 显式启用 `--reference=required` 且无 `reference/` | 补 `reference/reference.py` 或使用默认 `--reference=auto` |
| 改动没触发构建 | 文件不在任何算子目录下 | 确认路径，或用 `--common-dirs` 声明共享目录 |
