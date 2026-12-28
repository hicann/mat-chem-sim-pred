# SgemmFp16Cube

FP16 输入、Cube 单元计算的 SGEMM：按 transpose_a / transpose_b 的转置组合对 A、B 做矩阵乘，s_a、s_b 为输入缩放因子。

> 参赛提交的原样内核，**不是本仓库定义的正式算子**：无 Host API、无算子注册、不参与构建。
> 按主办方要求归档至 `competition` 分支，目录为 `<算子族>/<队伍名称>/<算子名>/`，队伍名称「我们两个真厉害」。
> 来源、哈希与校验方法见下方「来源与校验」。
> 算子族依据赛题题面「1.1 应用领域」归入 `pde/`：仿真前处理与代理模型推理：网格数据组装、谱元法单元矩阵装配、代理网络首层投影。

## 赛题与提交

| 项目 | 值 |
| --- | --- |
| 赛题 | `sgemmfp16cube`（P3035 SgemmFp16Cube） |
| 平台标签 | `量化`、`矩阵`、`Cube` |
| 工程形态 | 算子核函数工程(beta)，CANN 9.0.0 |
| 提交 ID | #1733860 |
| 提交时间 | 2026-12-03 15:35:49 UTC |
| 平台判题 | Pass（15 个用例） |
| 计入最终成绩 | 是 |

## 计算语义

赛题参考实现的接口为：

```python
sgemm_fp16_sim(A, B, s_a, s_b, transpose_a, transpose_b)
```

（签名摘自赛事官方 `reference.py`，该文件本身不随本目录提交，原因见下方「来源与校验」。）

样例工程的输出张量：

| 输出 | shape | dtype |
| --- | --- | --- |
| `C.bin` | `[1, 1, 1]` | `float32` |

## 内核结构

- 单文件 `kernel.asc`，4,903 行 / 242,764 字节
- 8 个 `__global__` 入口，由 `extern "C" run_kernel` 在运行时按形状分发
- 计算单元：Cube（`__cube__`）

<details><summary>入口列表（8 个）</summary>

- `SgemmFused`
- `SgemmFusedTileND2`
- `SgemmNarrow1x`
- `SgemmPureCubeFast1`
- `SgemmPureCubeK1`
- `SgemmPureCubeK1Scalar`
- `SgemmStreamSym`
- `SgemmTileND2SK`

</details>

## 验证状态

| 验证项 | 本仓库内状态 |
| --- | --- |
| 构建 | 未执行 |
| 功能正确性 | 未执行 |
| 精度阈值 | 未执行 |
| 性能 | 未执行 |

贡献者当前无可用昇腾设备，无法在本仓库的构建形态下复测。上表"平台判题"为赛事平台在提交当时给出的结论，
不等于本仓库的验证结果。欢迎具备环境的评审者补测并注明验证提交与结果。

## 来源与校验

内核取自赛事平台上该题的生效提交，除文件开头 13 行许可证头外，与提交原件**逐字节一致**。
机器可读的来源记录见同目录 [`manifest.json`](manifest.json)。

| 项目 | 值 |
| --- | --- |
| 提交原件 SHA-256 | `2eb802743b422655d717ca3b3951c1bf1fca2604670b97fcdd628de126f077c7` |
| 提交原件字节数 | 242,764 |
| 本目录正文 SHA-256 | `2eb802743b422655d717ca3b3951c1bf1fca2604670b97fcdd628de126f077c7` |
| 本目录正文字节数 | 242,764 |
| 许可证头行数 | 13 |
| 与提交原件的差异 | 无，逐字节一致 |

去掉许可证头即得本目录正文：

```bash
tail -n +14 kernel.asc | sha256sum
# 期望 2eb802743b422655d717ca3b3951c1bf1fca2604670b97fcdd628de126f077c7
```

赛事提交共 8 个文件，其余 7 个（`CMakeLists.txt`、`main.asc`、`reference.py`、`sample.py`、
`run.sh`、`requirements.txt`、`README.md`）与赛事官方模板逐字节相同，且不带任何版权与许可声明，
来源许可不明，因此未随本目录提交；它们的 SHA-256 记录在 `manifest.json` 的
`contest_template_files` 中，便于核对本内核确实配套官方模板运行。

## 移植待补项

- `op_host/`：Host API、参数校验、workspace 管理、tiling 与算子注册（`*_def.cpp`）
- `op_kernel/`：收敛 8 个特化入口为稳定的 kernel 入口
- `msopgen/sgemm_fp16_cube_msopgen.json`：公开入口描述
- `examples/`、`tests/`：ACLNN smoke 示例与含真实断言的测试
- 独立正确性基准与事先声明的精度阈值
