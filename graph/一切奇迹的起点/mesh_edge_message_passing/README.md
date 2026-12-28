# MeshEdgeMessagePassing

Fused Ascend C graph message-passing operator for unstructured mesh neural networks (MeshGraphNets / GNS style) on Ascend 910B (`ascend910b` / `ascend910_93`).

## Mathematical Definition

Given node embeddings $H \in \mathbb{R}^{N \times d_n}$, directed edges $(s_e, d_e)$ stored in `edge_index` $\in \mathbb{Z}^{2 \times E}$, edge attributes $F \in \mathbb{R}^{E \times d_e}$, edge projection $(W_e \in \mathbb{R}^{(2d_n+d_e)\times d_e}, b_e \in \mathbb{R}^{d_e})$, and node projection $(W_n \in \mathbb{R}^{(d_n+d_e)\times d_n}, b_n \in \mathbb{R}^{d_n})$:

1. **Edge update**:
   $$e'_k = \sigma\big([H_{s_k} \,\|\, H_{d_k} \,\|\, F_k]\, W_e + b_e\big)$$
2. **Destination scatter-sum aggregation**:
   $$a_v = \sum_{k:\, d_k = v} e'_k$$
3. **Node update**:
   $$\Delta_v = \sigma\big([H_v \,\|\, a_v]\, W_n + b_n\big), \quad H'_v = \begin{cases} H_v + \Delta_v & \text{if residual} \\ \Delta_v & \text{otherwise} \end{cases}$$

where $\sigma(x) = \max(x, 0)$ for `act == 0` (ReLU) and $\sigma(x) = \tanh(x)$ for `act == 1`.

## Operator Signature

| Kind | Name | Shape | DType |
| :--- | :--- | :--- | :--- |
| Input | `node` | `[N, d_n]` | `float32` |
| Input | `edge_index` | `[2, E]` | `int32` |
| Input | `edge_attr` | `[E, d_e]` | `float32` |
| Input | `we` | `[2 * d_n + d_e, d_e]` | `float32` |
| Input | `be` | `[d_e]` | `float32` |
| Input | `wn` | `[d_n + d_e, d_n]` | `float32` |
| Input | `bn` | `[d_n]` | `float32` |
| Output | `node_out` | `[N, d_n]` | `float32` |
| Output | `edge_out` | `[E, d_e]` | `float32` |
| Attr | `act` | scalar | `int` (`0` = ReLU, `1` = tanh) |
| Attr | `residual` | scalar | `bool` |

## Device Architecture (`op_kernel/kunit_me_*.h`)

The kernel runs as a `KERNEL_TYPE_MIX_AIC_1_2` operator with eight regime-specialized paths selected dynamically in tiling:

- **Cube+Vector streaming (`kunit_me_aic_compact.h`, `kunit_me_aic_ops.h`, `kunit_me_aiv_k1pull.h`, `kunit_me_aiv_front64.h`, `kunit_me_aiv_lownode32.h`)**:
  - Compact `d=64` K1 banded Cube GEMM paired with pull-based AIV aggregation and near-zero FP32 dot repair.
  - Large-mesh `d=64` double-buffered Cube front-end with cross-core pipelined upper/lower edge fusion and atomic scatter-add.
  - Low-node high-indegree `d=32` Cube edge projection paired with uniform-destination tree reduction and fast UB handoff.
- **On-UB vector graph paths (`kunit_me_aiv_wide64.h`, `kunit_me_aiv_highedge.h`, `kunit_me_aiv_small.h`, `kunit_me_vec_mat.h`)**:
  - Resident-UB `vgather`-transposed square and rectangular `MatMul` engines for `d in {8, 16, 32, 64}` and general padded `d_n <= 40, d_e <= 32`.
- **General streaming fallback (`kunit_me_aiv_general.h`)**:
  - Handles arbitrary shapes, unaligned dimensions, isolated nodes, self-loops, and duplicate edges.

## Verification

```bash
python3 -m pytest tests/test_mesh_edge_message_passing.py -q
python3 tests/test_mesh_edge_message_passing.py
```
