# RadialBasisBatch (`radial_basis_batch`)

`RadialBasisBatch` is an Ascend C CANN operator that expands batched interatomic neighbor distances into smooth radial Bessel basis features modulated by a polynomial cutoff envelope.

## Mathematical Formulation

Given batched pairwise distance tensor `d` of shape `[B, N, K]` and neighbor index tensor `idx` of shape `[B, N, K]`, together with attributes `r_c`, `r_min`, `n_b`, and `p`, the operator produces `rbf` of shape `[B, N, K, n_b]`:

1. **Lower-bound clamping**:
   $$r = \max(d, r_{\min}), \quad \Delta = r_c - r_{\min}, \quad x = \frac{r - r_{\min}}{\Delta}$$
2. **Spherical Bessel radial basis** for channels $n \in \{1, \dots, n_b\}$:
   $$\phi_n(r) = \begin{cases} \sqrt{\dfrac{2}{\Delta}} \dfrac{\sin(n \pi x)}{r - r_{\min}}, & x > 0 \\ \sqrt{\dfrac{2}{\Delta}} \dfrac{n \pi}{\Delta}, & x = 0 \end{cases}$$
3. **Smooth polynomial envelope**:
   $$E(r) = \max\left(0, 1 - \frac{r}{r_c}\right)^p$$
4. **Masking and output**:
   $$\text{rbf}[b, i, k, n-1] = \begin{cases} 0, & \text{idx}[b, i, k] = -1 \text{ or } r \ge r_c \\ \phi_n(r) \cdot E(r), & \text{otherwise} \end{cases}$$

## Supported Types & Shapes

| Role | Name | Dtype | Format | Shape |
| --- | --- | --- | --- | --- |
| Input 0 | `d` | `float32`, `float16` | `ND` | `[B, N, K]` |
| Input 1 | `idx` | `int32` | `ND` | `[B, N, K]` |
| Output 0 | `rbf` | `float32`, `float16` (matches `d`) | `ND` | `[B, N, K, n_b]` |

Required attributes:

- `r_c` (`float`): cutoff radius (`r_c > r_min`, `r_c > 0`)
- `r_min` (`float`): lower distance clamp
- `n_b` (`int`): number of radial basis channels (`1 <= n_b <= 16`)
- `p` (`int`): envelope polynomial order (`p >= 1`)

## Kernel Architecture & Dispatch Paths

The device implementation in `op_kernel/` evaluates the fundamental basis channel $u_0 = \phi_1(r) E(r)$ and Chebyshev recurrence factor $t = 2\cos(\pi x)$ using minimax Estrin/Horner polynomial approximations on Ascend AI Vector (AIV) units, followed by conflict-free Chebyshev expansion ($u_k = U_k(\cos(\pi x)) u_0$) and hardware `scatter_vnchwconv` SoA-to-AoS transposition:

- **Mode 1 (`RbfLeafF32Nb1`)**: Single-core fast path for `float32`, `n_b == 1`, `edges <= 512`.
- **Mode 2 (`RbfLeafF32Nb2`)**: Single-core fast path for `float32`, `n_b == 2`, `edges <= 64`, with constant-clamped fast exit and `vgather` AoS packing.
- **Mode 3 (`RbfTinyF32Nb8`)**: Single-core fast path for `float32`, `n_b == 8`, `edges <= 64`, with all-zero early exit.
- **Mode 4 (`RbfMedF32Nb8`)**: Multi-core balanced leaf path for `float32`, `n_b == 8`, `edges <= 2048`.
- **Mode 5 (`RbfLeafF32Nb9To16`)**: Multi-core degree-4 Estrin + 16-channel Chebyshev path for `float32`, `9 <= n_b <= 16`, `edges <= 4096` (using `vreducev2` compaction when `n_b < 16`).
- **Mode 6 (`RbfLeafF16Nb16`)**: Multi-core mixed-precision (`fp16` I/O, `fp32` core math) path for `float16`, `n_b == 16`, `edges <= 4096`.
- **Mode 7 (`RbfStreamF32Nb8`)**: Double-buffered multi-core streaming pipeline (`1536`-edge tiles) for large `float32`, `n_b == 8` workloads.
- **Mode 8 (`RbfGeneralStrided`)**: General strided multi-core fallback supporting arbitrary envelope orders `p`, both `float32`/`float16`, and any `1 <= n_b <= 16`.

## Directory Layout

- `msopgen/radial_basis_batch_msopgen.json`: `msopgen` operator specification.
- `op_host/`: Standalone tiling, validation, and direct ACL launcher (`radial_basis_batch_tiling.h`, `radial_basis_batch_host.h`, `radial_basis_batch_host.cpp`, `radial_basis_batch_def.cpp`).
- `op_kernel/`: Modular Ascend C vector headers (`kunit_rb_*.h`) and entry wrapper (`radial_basis_batch_kernel.cpp`).
- `opp/`: CANN OPP integration (`opp/op_host/radial_basis_batch.cpp`, `opp/op_kernel/radial_basis_batch.cpp`, `opp/test_aclnn_radial_basis_batch.cpp`).
- `examples/`: Direct ACL launch example.
- `tests/`: Python `pytest` reference/equivalence suite and C++ kernel unit test.

## Build & Test

### Python Reference & Polynomial Verification

```bash
pytest tests/test_radial_basis_batch.py -q
```

### Standalone CANN Build (on Ascend 910B environment)

```bash
cmake -B build \
  -DSOC_VERSION=Ascend910B1 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
```
