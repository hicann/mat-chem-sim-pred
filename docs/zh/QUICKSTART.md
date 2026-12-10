# 快速入门

本文只讲"怎么把它跑起来"。算子原理、API 与性能数据见各算子目录的 `README.md` 或 `docs/`。

## 1. 环境

| 依赖 | 要求 | 用途 |
|---|---|---|
| CANN Toolkit | 含 Ascend C 编译链（版本以 CI 镜像为准） | 编译算子、跑 NPU 用例 |
| Python | 3.9+ | 参考实现、pytest |
| CMake | >= 3.16 | 每个算子独立配置或顶层聚合 |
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

# 目录契约、打包契约与参考策略测试
python -m pytest tests/ut -q

# Python 参考实现
bash build.sh --python experimental/small_data
```

`--list` 会打印三类：可构建算子、Python 算子、暂缓构建的算子。

## 3. 编译单个算子

```bash
bash build.sh pid/pid_fopdt_basis_gemm_fit
bash build.sh --ops=pid_fopdt_basis_gemm_fit,selective_scan_1d -j8
bash build.sh --soc=Ascend910B3 geometry/dimenet_triplet_angle_fused
```

产物在 `<op>/build/`。清理：

```bash
bash build.sh --clean --all
```

## 4. 跑测试

```bash
# 编译 + ctest（需要 GTest；没有则只编译）
bash build.sh --ops=pid_fopdt_basis_gemm_fit --test

# 只编译，不跑 ctest
bash build.sh pid_fopdt_basis_gemm_fit --build-only

# 参考实现（CPU / pytest）
bash build.sh --reference-test pid/,time_series/,graph/,geometry/ -f pr_filelist.txt -j8
```

`--reference-test` 的契约：默认 `--reference=auto`，由 `pytest` 解析实际依赖，不强制固定 `reference/` 目录；
如需强制校验旧布局（要求存在 `reference/reference.py` 或 `reference/__init__.py`），可显式传入 `--reference=required`（缺失会打印 `[REF-MISSING]` 并以非零退出）；`--reference=off` 跳过前置目录检查。

## 5. 增量门禁（CI 同款）

CI 通过 `pr_filelist.txt` 驱动 `build.sh -f`：

```bash
# 生成文件清单（与 CI 的 get-pr 同口径）
git diff --name-only origin/master...HEAD > pr_filelist.txt

# 只构建受影响的算子（默认 UT 自动、reference 自动）
bash build.sh -f pr_filelist.txt --test

# Compile（CI stage2 同款）：只编受影响算子
bash build.sh -f pr_filelist.txt --build-only --shard=1/2

# ReferenceTest（CI stage_reference 同款）：CPU 参考测试
MATCHEM_REQUIRE_CANN=0 bash build.sh --reference-test --reference=auto -f pr_filelist.txt

# UT（CI stage3 同款）：ARM 编译 + ctest，分片
bash build.sh -f pr_filelist.txt --test --shard=1/2 --ut=auto

# 聚合运行受影响的 Python 项目与参考测试
bash build.sh -f pr_filelist.txt --python-tests --reference=auto

# 发布前严格门禁：缺 GTest、缺旧式 reference 目录直接失败
bash build.sh -f pr_filelist.txt --test --ut=required
bash build.sh -f pr_filelist.txt --reference-test --reference=required

# 纯文档 PR：直接短路，不编译
bash build.sh -f pr_filelist.txt
```

规则：

- 文件清单全是 `.md` → 编译阶段直接退出 0，并写 `build_out/skip_build.run`。
- 共享目录变更 → 所有受影响算子重建；默认共享目录由 `cmake/variables.cmake` 的族目录与 `DirectMatchDir` 推导，不必手写 `--common-dirs`。
- `cmake/` 或顶层 `CMakeLists.txt` 变更 → 视为全量受影响（`MATCHEM_GLOBAL_BUILD_PATHS`）。
- 清单里没有算子路径 → 退出 0，避免"没变更却报红"。
- `--reference=auto`（默认）由 pytest 解析实际依赖，不限制正确性基准目录；`required` 强制 `reference/` 布局，`off` 跳过前置目录检查。
- `--ut=auto` 在缺 GTest 时跳过 UT；`required` 直接失败；`off` 不编 UT。
- `--shard=i/N` 按受影响算子列表取模分片；workflow 只决定并发度，新增族不用改 workflow。

## 6. 新增算子

1. 在 `cmake/variables.cmake` 已登记的族目录下建算子目录（小写下划线）；
2. Ascend C 正式算子至少包含 `CMakeLists.txt`、`README.md`、`op_host/`、`op_kernel/`、`examples/`、`tests/`，且纳入构建的算子需具备 `msopgen/*.json`（正确性基准不限 `reference/` 路径，说明文档可集中在 `README.md`）；
3. `bash build.sh --list` 应能发现它，`python -m pytest tests/ut -q` 应通过；
4. 不需要改 `build.sh`、顶层 `CMakeLists.txt` 或 CI 工作流。

目录细节见 [appendix/dir_structure.md](appendix/dir_structure.md)，交付要求见 [CONTRIBUTING.md](../../CONTRIBUTING.md)。

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `cmake: command not found` | 未装 CMake | `bash install_deps.sh` 或自行安装 >= 3.16 |
| `Cannot find ascendc_kernel_cmake` | 未 source CANN 环境 | `source .../set_env.sh`，或设 `ASCEND_CANN_PACKAGE_PATH` |
| `[WARN] GTest not found` | 镜像无 GTest | 只编译不跑 UT，或在带 GTest 的镜像内运行 |
| `[REF-MISSING]` | 显式启用 `--reference=required` 且无 `reference/` | 补 `reference/reference.py` 或使用默认 `--reference=auto` |
| 改动没触发构建 | 文件不在任何算子目录下 | 确认路径，或用 `--common-dirs` 声明共享目录 |
