# 环境安装

## 1. CANN Toolkit

仅做 CPU 参考测试或公共层配置可跳到第 2 节。实际编译 Ascend C 时，按昇腾社区 CANN 安装指南安装 Toolkit（含 Ascend C 编译链），并确认：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
echo "$ASCEND_TOOLKIT_HOME"
command -v ccec
command -v msopgen || command -v msOpGen  # 仅 custom opp 打包需要
```

若 Toolkit 不在默认路径，设置：

```bash
export ASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest
```

仓根 `cmake/op_prelude.cmake` 优先使用 CMake 显式指定的 `ASCEND_CANN_PACKAGE_PATH`，再查同名环境变量、`ASCEND_TOOLKIT_HOME` 和常见安装根。`build.sh` 还会尝试加载 `ASCEND_HOME_PATH`、`ASCEND_TOOLKIT_HOME` 或常见路径下的 `set_env.sh`。

## 2. 构建依赖

```bash
bash install_deps.sh
```

脚本按发行版安装：`cmake`、`gcc/g++`、`make`、`python3`、`python3-pip`、`git`、`dos2unix`。
脚本不安装 CANN 或 GTest。默认 `--test --ut=auto` 在缺少 GTest 时告警并跳过 ctest；要验证 C++ UT，请另装 GTest 并使用 `--test --ut=required`。

## 3. Python 依赖

```bash
python3 -m pip install -r requirements.txt
```

基础依赖为 `numpy>=1.24,<3`、`torch>=2.0` 和 `pytest>=7.0`。建议在隔离的 Python 环境运行；NPU 环境应先核对 CANN、torch、torch_npu 与 NumPy 版本。部分参考测试脚本会用 pip 安装依赖。

- `experimental/dao` 额外依赖与 CANN 配套的 `pypto`；
- `experimental/matrca` 在目录内提供独立的 `requirements.txt`，`build.sh --python` 会在运行前按需安装。

## 4. 无 NPU 的机器能做什么

| 操作 | 是否需要 NPU | 说明 |
|---|---|---|
| `bash build.sh --list` | 否 | 只读目录与配置 |
| `python -m pytest tests/ut -q` | 否 | 目录契约、打包契约与参考策略测试 |
| `bash build.sh --python <op>` | 否 | CPU / pytest（`experimental/dao` 除外，需 PyPTO/NPU 环境） |
| `bash build.sh --reference-test ...` | 否 | CPU / pytest |
| `cmake -S . -B build/common-only -DMATCHEM_BUILD_OPS=OFF` | 否 | 只配置公共层 |
| `bash build.sh <族>/<算子>` | 编译通常无需卡 | 需要 CANN；本地未探测到时默认只配置并打印 `[SKIP]`。设 `MATCHEM_REQUIRE_CANN=1` 可强制检查 |
| `ctest` 中在设备上执行的用例 | 需要 | 无卡时仅运行 CPU 侧断言 |

## 5. 容器与 CI

CI 使用 CANN 社区镜像（见 `.gitcode/workflows/`）。本地复刻门禁时，可结合 `git diff --name-only origin/master...HEAD > pr_filelist.txt` 与 `build.sh -f pr_filelist.txt` 保持与 CI 同口径。
