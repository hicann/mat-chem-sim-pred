# MeshEdgeMessagePassing

网格图上的边消息传递：按 edge_index 收集端点特征，用 (We, be) 生成边消息并聚合到节点，再经 (Wn, bn) 与激活 act 更新节点特征，可选残差连接。

> 参赛提交的原样内核，**不是本仓库定义的正式算子**：无 Host API、无算子注册、不参与构建。
> 按主办方要求归档至 `competition` 分支，目录为 `<算子族>/<队伍名称>/<算子名>/`，队伍名称「我们两个真厉害」。
> 来源、哈希与校验方法见下方「来源与校验」。
> 算子族依据赛题题面「1.1 应用领域」归入 `pde/`：基于网格的图神经网络，AI 求解偏微分方程：外流场、气动载荷、注塑充填、热管理。

## 赛题与提交

| 项目 | 值 |
| --- | --- |
| 赛题 | `meshedgemessagepassing`（P3019 MeshEdgeMessagePassing） |
| 平台标签 | `融合` |
| 工程形态 | 算子核函数工程(beta)，CANN 9.0.0 |
| 提交 ID | #1752911 |
| 提交时间 | 2026-12-04 12:41:17 UTC |
| 平台判题 | Pass（15 个用例） |
| 计入最终成绩 | 是 |

## 计算语义

赛题参考实现的接口为：

```python
edge_message_passing(node, edge_index, edge_attr, We, be, Wn, bn, act, residual)
```

（签名摘自赛事官方 `reference.py`，该文件本身不随本目录提交，原因见下方「来源与校验」。）

样例工程的输出张量：

| 输出 | shape | dtype |
| --- | --- | --- |
| `node_out.bin` | `[8, 16]` | `float32` |
| `edge_out.bin` | `[8, 16]` | `float32` |

## 内核结构

- 单文件 `kernel.asc`，9,817 行 / 455,928 字节
- 12 个 `__global__` 入口，由 `extern "C" run_kernel` 在运行时按形状分发
- 计算单元：Vector（`__vector__`）

<details><summary>入口列表（12 个）</summary>

- `FusedColSeqStream`
- `FusedCubeMed1Sync`
- `FusedExactKMix`
- `FusedFallback`
- `FusedMicro16Clone`
- `FusedMix`
- `FusedNoSync16Vbrcb`
- `FusedNoSync32Vbrcb`
- `FusedNoSyncVbrcb`
- `FusedNoSyncVbrcbMod4`
- `FusedStrictHyperPipe`
- `FusedTinyScalar`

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

内核取自赛事平台上该题的生效提交。本仓库的 `pre-commit` 钩子（`trailing-whitespace`、`end-of-file-fixer`）不接受行尾空白，因此本目录正文相对提交原件有**仅限空白字符**的改动：原件第 7524 行去掉 10 个行尾空格。改动只涉及空白行，未触及任何代码字符。
机器可读的来源记录见同目录 [`manifest.json`](manifest.json)。

| 项目 | 值 |
| --- | --- |
| 提交原件 SHA-256 | `7056cd24f19c45863731b3a597c6078bff5c12e5c9dae5810ca742a09dbd13ee` |
| 提交原件字节数 | 455,928 |
| 本目录正文 SHA-256 | `29c1e526a332c7982c8058cef860483a7812054500e9131594424c277021e3d6` |
| 本目录正文字节数 | 455,918 |
| 许可证头行数 | 13 |
| 与提交原件的差异 | 原件第 7524 行去掉 10 个行尾空格 |

去掉许可证头即得本目录正文：

```bash
tail -n +14 kernel.asc | sha256sum
# 期望 29c1e526a332c7982c8058cef860483a7812054500e9131594424c277021e3d6
```

还原提交原件（仅此算子需要）：

```bash
python3 - <<'PY'
import hashlib
body = open('kernel.asc','rb').read().split(b'\n')[13:]
body = b'\n'.join(body)
lines = body.split(b'\n')
for d in [{"line_in_original": 7524, "chars_removed": 10}]:
    lines[d['line_in_original'] - 1] = b' ' * d['chars_removed']
orig = b'\n'.join(lines) + b'\n' * 0
print(hashlib.sha256(orig).hexdigest())
print('expected 7056cd24f19c45863731b3a597c6078bff5c12e5c9dae5810ca742a09dbd13ee')
PY
```

赛事提交共 8 个文件，其余 7 个（`CMakeLists.txt`、`main.asc`、`reference.py`、`sample.py`、
`run.sh`、`requirements.txt`、`README.md`）与赛事官方模板逐字节相同，且不带任何版权与许可声明，
来源许可不明，因此未随本目录提交；它们的 SHA-256 记录在 `manifest.json` 的
`contest_template_files` 中，便于核对本内核确实配套官方模板运行。

## 移植待补项

- `op_host/`：Host API、参数校验、workspace 管理、tiling 与算子注册（`*_def.cpp`）
- `op_kernel/`：收敛 12 个特化入口为稳定的 kernel 入口
- `msopgen/mesh_edge_message_passing_msopgen.json`：公开入口描述
- `examples/`、`tests/`：ACLNN smoke 示例与含真实断言的测试
- 独立正确性基准与事先声明的精度阈值
