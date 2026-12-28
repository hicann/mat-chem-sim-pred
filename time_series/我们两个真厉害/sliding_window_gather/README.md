# SlidingWindowGather

滑窗取数：按窗口长度 win、步长 stride 与膨胀 dilation 从序列中聚集滑动窗口视图。

> 参赛提交的原样内核，**不是本仓库定义的正式算子**：无 Host API、无算子注册、不参与构建。
> 按主办方要求归档至 `competition` 分支，目录为 `<算子族>/<队伍名称>/<算子名>/`，队伍名称「我们两个真厉害」。
> 来源、哈希与校验方法见下方「来源与校验」。
> 算子族依据赛题题面「1.1 应用领域」归入 `time_series/`：窗口类时序模型的输入准备：旋转机械振动诊断、电力负荷与电价预测。

## 赛题与提交

| 项目 | 值 |
| --- | --- |
| 赛题 | `slidingwindowgather`（P3032 SlidingWindowGather） |
| 平台标签 | `向量`、`索引` |
| 工程形态 | 算子核函数工程(beta)，CANN 9.0.0 |
| 提交 ID | #1528742 |
| 提交时间 | 2026-11-25 00:28:53 UTC |
| 平台判题 | Pass（15 个用例） |
| 计入最终成绩 | 是 |

## 计算语义

赛题参考实现的接口为：

```python
sliding_window(x, win, stride, dilation)
```

（签名摘自赛事官方 `reference.py`，该文件本身不随本目录提交，原因见下方「来源与校验」。）

样例工程的输出张量：

| 输出 | shape | dtype |
| --- | --- | --- |
| `out.bin` | `[3, 4, 1]` | `float32` |
| `index.bin` | `[3, 4]` | `int32` |

## 内核结构

- 单文件 `kernel.asc`，1,569 行 / 73,197 字节
- 15 个 `__global__` 入口，由 `extern "C" run_kernel` 在运行时按形状分发
- 计算单元：Vector（`__vector__`）

<details><summary>入口列表（15 个）</summary>

- `SlidingWindowGatherDenseMulti`
- `SlidingWindowGatherDenseSingle`
- `SlidingWindowGatherGen`
- `SlidingWindowGatherOverlapDirect`
- `SlidingWindowGatherOverlapHalf`
- `SlidingWindowGatherOverlapPack`
- `SlidingWindowGatherOverlapWin`
- `SlidingWindowGatherOverlapWinDirect`
- `SlidingWindowGatherTinyC1`
- `SlidingWindowGatherTinyDense`
- `SlidingWindowGatherTinyDense24`
- `SlidingWindowGatherTinyGap`
- `SlidingWindowGatherTinyGapFast`
- `SlidingWindowGatherTinyScalar`
- `SlidingWindowGatherTinyVec`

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
| 提交原件 SHA-256 | `32fbb745b326ce90575b1f31ab2220741dbb7e7c345858670c0056a227f7b7d3` |
| 提交原件字节数 | 73,197 |
| 本目录正文 SHA-256 | `32fbb745b326ce90575b1f31ab2220741dbb7e7c345858670c0056a227f7b7d3` |
| 本目录正文字节数 | 73,197 |
| 许可证头行数 | 13 |
| 与提交原件的差异 | 无，逐字节一致 |

去掉许可证头即得本目录正文：

```bash
tail -n +14 kernel.asc | sha256sum
# 期望 32fbb745b326ce90575b1f31ab2220741dbb7e7c345858670c0056a227f7b7d3
```

赛事提交共 8 个文件，其余 7 个（`CMakeLists.txt`、`main.asc`、`reference.py`、`sample.py`、
`run.sh`、`requirements.txt`、`README.md`）与赛事官方模板逐字节相同，且不带任何版权与许可声明，
来源许可不明，因此未随本目录提交；它们的 SHA-256 记录在 `manifest.json` 的
`contest_template_files` 中，便于核对本内核确实配套官方模板运行。

## 移植待补项

- `op_host/`：Host API、参数校验、workspace 管理、tiling 与算子注册（`*_def.cpp`）
- `op_kernel/`：收敛 15 个特化入口为稳定的 kernel 入口
- `msopgen/sliding_window_gather_msopgen.json`：公开入口描述
- `examples/`、`tests/`：ACLNN smoke 示例与含真实断言的测试
- 独立正确性基准与事先声明的精度阈值
