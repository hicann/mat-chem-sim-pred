# CgTensorProduct CANN Operator

`CgTensorProduct` computes the equivariant Clebsch-Gordan (CG) tensor product contraction over batched irreducible spherical-harmonic representations on Huawei Ascend NPUs using Ascend C.

## Mathematical Formulation

Given two batched spherical feature tensors $a \in \mathbb{R}^{BN \times w_1}$ ($w_1 = 2 l_1 + 1$) and $b \in \mathbb{R}^{BN \times w_2}$ ($w_2 = 2 l_2 + 1$), per-path CG coupling weights $W \in \mathbb{R}^{P \times (2 L_o + 1) \times w_1 \times w_2}$, and a path descriptor table $\text{path} \in \mathbb{Z}^{P \times 4}$ whose row $p$ specifies $(l_{\text{out}}, o_a, o_b, o_o)$:

$$\text{out}[n, o_o + m_o] = \sum_{p:\, \text{writes } (o_o + m_o)} \sum_{m_1=0}^{w_1-1} \sum_{m_2=0}^{w_2-1} W[p, m_o, m_1, m_2] \, a[n, o_a + m_1] \, b[n, o_b + m_2]$$

for $n \in [0, BN)$ and $m_o \in [0, 2 l_{\text{out}} + 1)$.

## Operator Interface

| Role | Name | Dtype | Format | Shape |
| :--- | :--- | :--- | :--- | :--- |
| Input | `a` | `float32` | `ND` | `[BN, 2*l_1 + 1]` |
| Input | `b` | `float32` | `ND` | `[BN, 2*l_2 + 1]` |
| Input | `w` | `float32` | `ND` | `[P, 2*Lo + 1, 2*l_1 + 1, 2*l_2 + 1]` |
| Input | `path` | `int32` | `ND` | `[P, 4]` |
| Output | `out` | `float32` | `ND` | `[BN, width]` |
| Attr | `l_1` | `int64` | required | Angular order of `a` |
| Attr | `l_2` | `int64` | required | Angular order of `b` |

## Dispatch Paths (Vector & Mix Cube/Vector)

The operator runs under `KERNEL_TYPE_MIX_AIC_1_2` and selects one of nine specialized device routes based on problem geometry:

1. **Scalar (`kRouteS1`)**: Single-element scalar contraction (`BN = P = K = lo_rows = width = 1`).
2. **Single-Row Vector (`kRouteBn1`)**: Broadcast vector contraction for `BN = 1`, `w1, w2 <= 3`.
3. **Scalar-Output Vector (`kRouteW1`)**: 3x3 deinterleaved contraction for `width = 1`, `BN <= 8`, `P <= 2`.
4. **Small-Batch Vector (`kRouteR8`)**: 8-row SOA vector contraction with `scatter_vnchwconv_b32` transpose (`BN <= 16`).
5. **Medium-Batch Vector (`kRouteVec64`)**: 64-row 3x3 vector contraction (`BN <= 64`, `P <= 4`).
6. **Multi-Core 3x3 Weight-Merged Vector (`kRouteC13`)**: 4-bank weight accumulation across paths + outer-product contraction (`BN <= 1024`, `P <= 32`).
7. **Mix AIC/AIV Dual-Precision Cube (`kRouteC14Fast`)**: Large `7x7` contractions (`16384 <= BN <= nb_aic * 5632`, `nb_aic >= 16`) combining TwoSum high/low weight splitting on AIV, dual `mad` accumulation on AIC, 3-buffer cancellation screening, and Dekker-Veltkamp exact EFT rescue.
8. **Mix AIC/AIV Cube (`kRouteC14Cube`)**: Large `7x7` contractions (`BN >= 4096`) with double-buffered AIV-to-AIC pipeline, tail phases, and global/local exact EFT rescue.
9. **General Fallback (`kRouteGeneral`)**: Arbitrary `(l_1, l_2, P, width)` and non-zero `(oa, ob)` path offsets across AIV cores.

## Directory Layout

- `msopgen/cg_tensor_product_msopgen.json`: `msopgen` operator specification.
- `op_host/`: Direct host tiling, validation, launch wrapper (`cg_tensor_product_host.*`), and OpDef (`cg_tensor_product_def.cpp`).
- `op_kernel/`: Modular Ascend C headers (`kunit_cg_*.h`) and kernel entry (`cg_tensor_product_kernel.cpp`).
- `opp/`: Self-contained OPP host tiling/InferShape (`opp/op_host/cg_tensor_product.cpp`), OPP kernel entry (`opp/op_kernel/cg_tensor_product.cpp`), and ACLNN smoke test (`opp/test_aclnn_cg_tensor_product.cpp`).
- `examples/`: Direct ACL launch example.
- `tests/`: Python/NumPy reference pytest suite and C++ kernel/tiling unit tests.

## Build and Verification

```bash
pytest tests/test_cg_tensor_product.py -q
cmake -B build -DSOC_VERSION=Ascend910B1 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
```
