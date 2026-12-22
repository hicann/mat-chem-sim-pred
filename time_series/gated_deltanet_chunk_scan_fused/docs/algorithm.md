# Gated DeltaNet Matrix-Memory Scan Algorithm Specification

## 1. Mathematical Formulation

Given query, key, and value projections $q, k, v \in \mathbb{R}^{B \times H \times L \times D}$, scalar forget gate $\alpha \in (0, 1]^{B \times H \times L}$, Delta writing rate $\beta \in [0, 2]^{B \times H \times L}$, and initial associative matrix state $S_0 \in \mathbb{R}^{B \times H \times D \times D}$:

For each batch $b \in [0, B)$ and head $h \in [0, H)$, starting from $S = S_0[b, h]$, iterate over $t = 0, \dots, L - 1$:

$$\hat{v}_t = S k_t, \qquad u_t = \beta_t (v_t - \hat{v}_t)$$

$$S \leftarrow \alpha_t S + u_t k_t^\top, \qquad o_t = S q_t$$

Equivalently, $S_t = S_{t-1}(\alpha_t I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$. When $\alpha_t = 1$ and $\|k_t\|_2 = 1$:

- $\beta_t = 1$ performs exact orthogonal projection erasure along $k_t$ and writes $v_t$ in one step ($S_t k_t = v_t$).
- $\beta_t = 2, v_t = 0$ applies an exact Householder reflection $S_t = S_{t-1}(I - 2 k_t k_t^\top)$.

## 2. Boundary Conditions & Constraints

- `1 <= B <= 256`, `1 <= H <= 32`, `1 <= L <= 4096`
- `D in {8, 16, 24, 32, 40, 48, 56, 64}` (`8 <= D <= 64` and `D % 8 == 0`)
- All inputs and outputs are `float32` (`FORMAT_ND`).

## 3. Ascend C Implementation Strategy

1. **Multi-Core Parallelism**: Flattens `totalHeads = B * H` across up to 64 AI Cores.
2. **Key-Major UB Layout**: Transposes `init_state` once per sequence into `S_by_k[j, i] = S[i, j]` (`16 KB` max). Every `S_by_k[j, :]` vector of length `D` is 32-byte aligned (`D % 8 == 0`), turning matrix-vector products and rank-1 updates into 4-way unrolled `Muls` + `Add` vector pipelines.
3. **Sequence Tiling**: Streams `q, k, v, alpha, beta, out` in tiles of `tileL = 32` via `DataCopyPad` + `pipe_barrier(PIPE_ALL)`, keeping total UB usage at `66.25 KB` (`<= 140 KB`) with zero stack arrays.

## 4. Precision Threshold Declaration

- Target accuracy vs `reference/reference.py` (`float32`): `max_abs_err <= 1e-4`, `rtol <= 1e-4`.
