# RevINNorm

RevIN 可逆实例归一化：沿时间维做实例归一化并输出 mean / stddev 以便反归一化，affine 为真时再施加 (gamma, beta) 仿射变换，eps 防止除零。

> 参赛提交的原样内核，**不是本仓库定义的正式算子**：无 Host API、无算子注册、不参与构建。
> 按主办方要求归档至 `competition` 分支，目录为 `<算子族>/<队伍名称>/<算子名>/`，队伍名称「我们两个真厉害」。
> 来源、哈希与校验方法见下方「来源与校验」。
> 算子族依据赛题题面「1.1 应用领域」归入 `time_series/`：时序基座模型输入层的可逆实例归一化：设备剩余寿命评估等。

## 赛题与提交

| 项目 | 值 |
| --- | --- |
| 赛题 | `revinnorm`（P3028 RevINNorm） |
| 平台标签 | `归一化`、`向量` |
| 工程形态 | 算子核函数工程(beta)，CANN 9.0.0 |
| 提交 ID | #1632991 |
| 提交时间 | 2026-11-29 10:23:11 UTC |
| 平台判题 | Pass（15 个用例） |
| 计入最终成绩 | 是 |

## 计算语义

赛题参考实现的接口为：

```python
revin_norm(x, eps, affine, gamma, beta)
```

（签名摘自赛事官方 `reference.py`，该文件本身不随本目录提交，原因见下方「来源与校验」。）

样例工程的输出张量：

| 输出 | shape | dtype |
| --- | --- | --- |
| `y.bin` | `[1, 2, 1]` | `float32` |
| `mean.bin` | `[1, 1]` | `float32` |
| `std.bin` | `[1, 1]` | `float32` |

## 内核结构

- 单文件 `kernel.asc`，6,425 行 / 302,264 字节
- 21 个 `__global__` 入口，由 `extern "C" run_kernel` 在运行时按形状分发
- 计算单元：Vector（`__vector__`）

<details><summary>入口列表（21 个）</summary>

- `revin_c1_2p_leaf`
- `revin_c1_512_fast`
- `revin_c1_long`
- `revin_c4_pow2_fast`
- `revin_l1`
- `revin_l1_tiny`
- `revin_l2_ub`
- `revin_scalar`
- `revin_short_l3vg_v2`
- `revin_short_packed`
- `revin_short_padded`
- `revin_small_gen`
- `revin_small_pow2`
- `revin_tiny`
- `revin_tiny128`
- `revin_tiny_c2p2`
- `revin_tiny_l2c2`
- `revin_wide_1pass`
- `revin_wide_packed`
- `revin_wide_split64_fast`
- `revin_wide_split64_gen128`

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
| 提交原件 SHA-256 | `fca7ca5afbc5e0a59ac1f98f32423472748479a0f291c8b2fbf1ee269302ff66` |
| 提交原件字节数 | 302,264 |
| 本目录正文 SHA-256 | `fca7ca5afbc5e0a59ac1f98f32423472748479a0f291c8b2fbf1ee269302ff66` |
| 本目录正文字节数 | 302,264 |
| 许可证头行数 | 13 |
| 与提交原件的差异 | 无，逐字节一致 |

去掉许可证头即得本目录正文：

```bash
tail -n +14 kernel.asc | sha256sum
# 期望 fca7ca5afbc5e0a59ac1f98f32423472748479a0f291c8b2fbf1ee269302ff66
```

赛事提交共 8 个文件，其余 7 个（`CMakeLists.txt`、`main.asc`、`reference.py`、`sample.py`、
`run.sh`、`requirements.txt`、`README.md`）与赛事官方模板逐字节相同，且不带任何版权与许可声明，
来源许可不明，因此未随本目录提交；它们的 SHA-256 记录在 `manifest.json` 的
`contest_template_files` 中，便于核对本内核确实配套官方模板运行。

## 移植待补项

- `op_host/`：Host API、参数校验、workspace 管理、tiling 与算子注册（`*_def.cpp`）
- `op_kernel/`：收敛 21 个特化入口为稳定的 kernel 入口
- `msopgen/revin_norm_msopgen.json`：公开入口描述
- `examples/`、`tests/`：ACLNN smoke 示例与含真实断言的测试
- 独立正确性基准与事先声明的精度阈值
