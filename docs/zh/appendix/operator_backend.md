# 算子后端（Ascend C / PyPTO）

算子族（family）与后端（backend）分别表示业务能力和实现方式：

- family：`md/`、`pde/`、`graph/`、`geometry/`、`pid/`、`time_series/`，按业务能力划分；
- backend：`ascendc`、`pypto`，按实现与构建方式划分。

## 1. 算子声明

六族当前没有声明 `backend: pypto` 的算子。`experimental/dao` 使用 PyPTO 但属于独立 Python 项目，经 `bash build.sh --python experimental/dao` 调用，不纳入六族后端统计。新算子可参考 [PyPTO 模板](../../../template/pypto_op/op.yaml) 在目录下放 `op.yaml`：

```yaml
backend: pypto
soc:
  - Ascend910B1
  - Ascend910C
build: python3 -m pip install -e .
test: python3 -m pytest tests -q
package: python3 -m build --wheel
```

- 没有 `op.yaml` 的存量算子按 `backend: ascendc` 兼容；
- `build` / `test` / `package` 是在算子目录内执行的 shell 命令。脚本按单行 `key: value` 提取字段，不解析多行命令，也不会依据 `soc` 列表自动筛选；
- Ascend C 算子不需要写这些命令，继续走 CMake 路径；
- PyPTO 算子必须有 `pyproject.toml` 和 `tests/`。

## 2. build.sh 的分派

```bash
# 只处理 Ascend C 算子
bash build.sh -f pr_filelist.txt --backend=ascendc --build-only

# 只处理 PyPTO 算子
bash build.sh -f pr_filelist.txt --backend=pypto --test

# 全部（默认）
bash build.sh --list
```

分派规则：

| backend | 发现条件 | 编译 | 测试 | 打包 |
|---|---|---|---|---|
| ascendc | `CMakeLists.txt` | cmake + ascendc | GTest + ctest | msopgen custom opp `.run` |
| pypto | `op.yaml` | `op.yaml: build` | `op.yaml: test` | `op.yaml: package` |

显式指定 `--backend` 时先过滤，再按 `--shard` 分片；不指定时默认为 `all`，不会自动排除 PyPTO。`--list` 只过滤常规构建列表。没有匹配算子时，构建命令输出 `[SKIP]`，不能作为已执行测试的证据。

## 3. CI

主流水线新增两个 job，默认关闭：

```yaml
env:
  PYPTO_ENABLED: ${{ vars.PYPTO_ENABLED }}
```

- `JOB_compile_pypto`：stage2 Compile，`--backend=pypto --build-only`
- `JOB_ut_pypto`：stage3 UT，`--backend=pypto --test`

两个 job 默认复用 Ascend C 的 ARM 镜像：

```yaml
image: ${{ vars.PYPTO_IMAGE || format('.../ci_cann/{0}', jobs.JOB_image.outputs.Compile_Ascend_ARM) }}
```

`PYPTO_IMAGE` 只是可选覆盖，不是必填。启用条件：

1. 仓库变量 `PYPTO_ENABLED=true`；
2. Ascend C 的 ARM 镜像里预装与 CANN 匹配的 pypto（推荐），或设置
   `PYPTO_IMAGE` 指向同版本、带 pypto 的镜像；
3. 至少有一个 `backend: pypto` 的算子。

两个 job 在构建前都会跑：

```bash
python3 -c "import pypto; print(pypto.__version__)"
```

该步骤只检查能否导入并读取版本号，未自动比对 CANN 兼容矩阵。常规 ARM 分片没有显式传入 `--backend=ascendc`，接入首个 PyPTO 算子前还需核查默认分片的环境与选择范围。

如果 PyPTO 只能 x86 编译，把两个 job 的 `runs-on` 改回 `arch=x64`，并设置
`PYPTO_IMAGE` 为同版本 x86 镜像；环境版本仍保持同一套，不维护两套无关环境。

## 4. 依赖与版本

在本地执行第 3 节的导入检查后，还需核对 PyPTO 与 CANN 的版本兼容性。建议：

- 在镜像里预装 pypto，而不是 job 里临时 `pip install`；
- 若必须临时安装，使用内网 wheel 或 `requirements/pypto-<cann>.txt` 固定版本；
- 版本不匹配直接失败，不要让它退化成 `ModuleNotFoundError` 或静默跳过。

## 5. 打包形态

`scripts/package_pypto.sh` 在算子目录清理 `dist/` 后执行 `package`（默认 `python3 -m build --wheel`）。必须生成 `dist/*.whl` 或 `dist/*.tar.gz`，仅生成 `.run` 会失败。脚本收集制品并写出 `manifest_pypto.json`。单独运行脚本时默认输出至 `build_out/pypto/`；经 `build.sh --package` 调用时默认是 `build_out/opp/`，可显式覆盖：

```bash
bash build.sh --backend=pypto --package --package-out=build_out/pypto --all
```

## 6. 新增第一个 PyPTO 算子

```bash
mkdir -p time_series/my_pypto_op/tests
# 写 op.yaml、pyproject.toml、实现和 tests
bash build.sh --backend=pypto --list          # 应能看到它
bash build.sh time_series/my_pypto_op --test  # 本地跑 build + test
python3 -m pytest time_series/my_pypto_op/tests -q
python3 -m pytest tests/ut -q
```

注意：`tests/ut/test_repo_layout.py` 的目录发现依赖 `CMakeLists.txt`，纯 `op.yaml` 目录不会进入该检查。需单独确认 `--list` 结果和实际测试日志。打开 `PYPTO_ENABLED` 才会运行专用 PyPTO job。
