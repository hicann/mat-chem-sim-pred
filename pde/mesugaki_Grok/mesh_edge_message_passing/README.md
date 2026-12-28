# MeshEdgeMessagePassing

MeshGraphNet 网格图神经网络的融合边更新与节点更新消息传递 Ascend C 算子，单次调用完成边特征投影、按目标节点确定性有序归约及节点残差更新。

## 功能与算法

输入节点特征 `node[N, d_n]`、边索引 `edge_index[2, E]`（源节点、目标节点）、边特征 `edge_attr[E, d_e]` 与两组权重偏置 `(We, be)`、`(Wn, bn)`：

1. 边更新：`e'_ij = act(We · [h_i || h_j || e_ij] + be)`；
2. 确定性目标节点归约：`g_j = Σ_{e: dst(e)=j} e'_e`（按边索引升序累加，保留自环与重复边，孤立节点归约量为 0）；
3. 节点更新：`h'_j = (residual ? h_j : 0) + act(Wn · [h_j || g_j] + bn)`，`act ∈ {0: ReLU, 1: tanh}`。

Kernel 侧结合小图零 workspace 向量路径、高入度分块路径与大规模原生 FP32 Cube + Vector 混合（`MIX_AIC_1_2`）L2 Ring 流水线，避免物化拼接中间张量 `[E, 2d_n + d_e]`。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `node` | `[N, d_n]` | `float32` | 节点特征 |
| 输入 | `edge_index` | `[2, E]` | `int32` | 第 0 行为源节点，第 1 行为目标节点 |
| 输入 | `edge_attr` | `[E, d_e]` | `float32` | 边特征 |
| 输入 | `We`, `be` | `[2d_n+d_e, d_e]`, `[d_e]` | `float32` | 边更新权重与偏置 |
| 输入 | `Wn`, `bn` | `[d_n+d_e, d_n]`, `[d_n]` | `float32` | 节点更新权重与偏置 |
| 输出 | `node_out`, `edge_out` | `[N, d_n]`, `[E, d_e]` | `float32` | 更新后的节点与边特征 |
| 属性 | `act`, `residual` | 标量 | `int`, `bool` | `act`: 0=ReLU / 1=tanh；`residual`: 默认 `true` |

- 规模约束：`N ∈ [1, 1048576]`、`E ∈ [0, 4194304]`、`d_n, d_e ∈ [1, 256]`、`E(2d_n+d_e)+N(d_n+d_e) <= 2²⁸`。
- 精度判据：Frobenius 相对误差 `<= 1e-5` 且逐元素 `<= 1e-6·max(1, ||g||_inf) + 1e-6·|g_i|`。

## 构建与测试

```bash
bash build.sh pde/mesugaki_Grok/mesh_edge_message_passing --soc=Ascend910B1 --test
python -m pytest -q pde/mesugaki_Grok/mesh_edge_message_passing/tests/test_mesh_edge_message_passing.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方用例通过，覆盖单边、孤立节点、自环、重复边、单节点高入度（`E=10000`）、非对齐维（`d_n=36, d_e=20`）、`tanh`/`residual=false` 与大规模图（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `MeshEdgeMessagePassing` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh pde/mesugaki_Grok/mesh_edge_message_passing --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_mesh_edge_message_passing.cpp` 真机复跑尚未在无卡本机执行。
