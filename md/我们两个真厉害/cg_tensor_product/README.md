# CGTensorProduct

Clebsch-Gordan 张量积收缩：按 path 给出的耦合路径，对两个不可约表示张量 a、b 与外部权重 W 做等变张量积（MACE / e3nn 中的 conv_tp 计算）。

> 参赛提交的原样内核，**不是本仓库定义的正式算子**：无 Host API、无算子注册、不参与构建。
> 按主办方要求归档至 `competition` 分支，目录为 `<算子族>/<队伍名称>/<算子名>/`，队伍名称「我们两个真厉害」。
> 来源、哈希与校验方法见下方「来源与校验」。
> 算子族依据赛题题面「1.1 应用领域」归入 `md/`：等变图神经网络：分子与材料势函数、催化剂表面吸附能预测。

## 赛题与提交

| 项目 | 值 |
| --- | --- |
| 赛题 | `cgtensorproduct`（P3024 CGTensorProduct） |
| 平台标签 | `融合` |
| 工程形态 | 算子核函数工程(beta)，CANN 9.0.0 |
| 提交 ID | #1727368 |
| 提交时间 | 2026-12-03 10:34:33 UTC |
| 平台判题 | Pass（15 个用例） |
| 计入最终成绩 | 是 |

## 计算语义

赛题参考实现的接口为：

```python
cg_contract(a, b, W, path, l_1, l_2)
```

（签名摘自赛事官方 `reference.py`，该文件本身不随本目录提交，原因见下方「来源与校验」。）

样例工程的输出张量：

| 输出 | shape | dtype |
| --- | --- | --- |
| `out.bin` | `[64, 9]` | `float32` |

## 内核结构

- 单文件 `kernel.asc`，5,371 行 / 233,730 字节
- 13 个 `__global__` 入口，由 `extern "C" run_kernel` 在运行时按形状分发
- 计算单元：Vector（`__vector__`）

<details><summary>入口列表（13 个）</summary>

- `cg_tensor_product_custom_general`
- `cg_tensor_product_custom_large_mix`
- `cg_tensor_product_custom_short_weff3`
- `cg_tensor_product_custom_tiny1`
- `cg_tensor_product_custom_tiny_3x3_p2`
- `cg_tensor_product_custom_tiny_3x3_single`
- `cg_tensor_product_custom_tiny_r1_3x1`
- `cg_tensor_product_custom_tiny_r1_3x3`
- `cg_tensor_product_custom_tiny_r1_w3_multi`
- `cg_tensor_product_custom_tiny_scalar`
- `cg_tensor_product_custom_tiny_vec`
- `cg_tensor_product_custom_tiny_w1`
- `cg_tensor_product_custom_tiny_w1_s1`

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
| 提交原件 SHA-256 | `12fa252cc2de57ca5ec99dea8d714a6095393cf2534e768257d50d95aab1c077` |
| 提交原件字节数 | 233,730 |
| 本目录正文 SHA-256 | `12fa252cc2de57ca5ec99dea8d714a6095393cf2534e768257d50d95aab1c077` |
| 本目录正文字节数 | 233,730 |
| 许可证头行数 | 13 |
| 与提交原件的差异 | 无，逐字节一致 |

去掉许可证头即得本目录正文：

```bash
tail -n +14 kernel.asc | sha256sum
# 期望 12fa252cc2de57ca5ec99dea8d714a6095393cf2534e768257d50d95aab1c077
```

赛事提交共 8 个文件，其余 7 个（`CMakeLists.txt`、`main.asc`、`reference.py`、`sample.py`、
`run.sh`、`requirements.txt`、`README.md`）与赛事官方模板逐字节相同，且不带任何版权与许可声明，
来源许可不明，因此未随本目录提交；它们的 SHA-256 记录在 `manifest.json` 的
`contest_template_files` 中，便于核对本内核确实配套官方模板运行。

## 移植待补项

- `op_host/`：Host API、参数校验、workspace 管理、tiling 与算子注册（`*_def.cpp`）
- `op_kernel/`：收敛 13 个特化入口为稳定的 kernel 入口
- `msopgen/cg_tensor_product_msopgen.json`：公开入口描述
- `examples/`、`tests/`：ACLNN smoke 示例与含真实断言的测试
- 独立正确性基准与事先声明的精度阈值
