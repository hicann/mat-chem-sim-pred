# EdgeIndexCoalesce

对 COO 边表 (src, dst) 去重排序并聚合重复边的 attr，输出规范化后的边索引与边属性，num_nodes 决定索引范围。

> 参赛提交的原样内核，**不是本仓库定义的正式算子**：无 Host API、无算子注册、不参与构建。
> 按主办方要求归档至 `competition` 分支，目录为 `<算子族>/<队伍名称>/<算子名>/`，队伍名称「我们两个真厉害」。
> 来源、哈希与校验方法见下方「来源与校验」。
> 算子族依据赛题题面「1.1 应用领域」归入 `pde/`：网格类图神经网络与图网络模拟器构造图结构时的重复边合并。

## 赛题与提交

| 项目 | 值 |
| --- | --- |
| 赛题 | `edgeindexcoalesce__v2`（P3204 EdgeIndexCoalesce） |
| 平台标签 | `向量`、`索引` |
| 工程形态 | 算子核函数工程(beta)，CANN 9.0.0 |
| 提交 ID | #1689658 |
| 提交时间 | 2026-12-01 21:58:30 UTC |
| 平台判题 | Pass（15 个用例） |
| 计入最终成绩 | 是 |

## 计算语义

赛题参考实现的接口为：

```python
edge_index_coalesce(src, dst, attr, num_nodes)
```

（签名摘自赛事官方 `reference.py`，该文件本身不随本目录提交，原因见下方「来源与校验」。）

样例工程的输出张量：

| 输出 | shape | dtype |
| --- | --- | --- |
| `out_src.bin` | `[2]` | `int32` |
| `out_dst.bin` | `[2]` | `int32` |
| `out_attr.bin` | `[2, 1]` | `float32` |
| `inverse.bin` | `[3]` | `int32` |

## 内核结构

- 单文件 `kernel.asc`，5,500 行 / 242,290 字节
- 14 个 `__global__` 入口，由 `extern "C" run_kernel` 在运行时按形状分发
- 计算单元：Vector（`__vector__`）

<details><summary>入口列表（14 个）</summary>

- `edge_index_coalesce_custom_compact`
- `edge_index_coalesce_custom_coop16_w32`
- `edge_index_coalesce_custom_fast512_m0_w16`
- `edge_index_coalesce_custom_fast512_m0_w4`
- `edge_index_coalesce_custom_fast512_m0_w8`
- `edge_index_coalesce_custom_fast512_m1`
- `edge_index_coalesce_custom_large`
- `edge_index_coalesce_custom_noattr512`
- `edge_index_coalesce_custom_parallel`
- `edge_index_coalesce_custom_parallel512`
- `edge_index_coalesce_custom_single`
- `edge_index_coalesce_custom_single_w8`
- `edge_index_coalesce_custom_tiny`
- `edge_index_coalesce_custom_tiny3_packed`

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
| 提交原件 SHA-256 | `a06fcf5d5a59720c7b684c2ea5690ed099cab84aaa0c388a0cc4836e2909c078` |
| 提交原件字节数 | 242,290 |
| 本目录正文 SHA-256 | `a06fcf5d5a59720c7b684c2ea5690ed099cab84aaa0c388a0cc4836e2909c078` |
| 本目录正文字节数 | 242,290 |
| 许可证头行数 | 13 |
| 与提交原件的差异 | 无，逐字节一致 |

去掉许可证头即得本目录正文：

```bash
tail -n +14 kernel.asc | sha256sum
# 期望 a06fcf5d5a59720c7b684c2ea5690ed099cab84aaa0c388a0cc4836e2909c078
```

赛事提交共 8 个文件，其余 7 个（`CMakeLists.txt`、`main.asc`、`reference.py`、`sample.py`、
`run.sh`、`requirements.txt`、`README.md`）与赛事官方模板逐字节相同，且不带任何版权与许可声明，
来源许可不明，因此未随本目录提交；它们的 SHA-256 记录在 `manifest.json` 的
`contest_template_files` 中，便于核对本内核确实配套官方模板运行。

## 移植待补项

- `op_host/`：Host API、参数校验、workspace 管理、tiling 与算子注册（`*_def.cpp`）
- `op_kernel/`：收敛 14 个特化入口为稳定的 kernel 入口
- `msopgen/edge_index_coalesce_msopgen.json`：公开入口描述
- `examples/`、`tests/`：ACLNN smoke 示例与含真实断言的测试
- 独立正确性基准与事先声明的精度阈值
