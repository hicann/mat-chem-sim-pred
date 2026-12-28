# SphericalHarmonicsYlm CANN Operator

## Overview

`SphericalHarmonicsYlm` evaluates real spherical harmonics $Y_{l}^{m}(\hat{r})$ up to maximum angular momentum degree `lmax` ($0 \le l_{\max} \le 4$) for batches of 3D direction vectors on Ascend AI processors.

For each input vector $\mathbf{d} = (x, y, z) \in \mathbb{R}^3$ with unit direction $\hat{r} = \mathbf{d} / \|\mathbf{d}\|_2 = (\hat{x}, \hat{y}, \hat{z})$ and azimuth $\phi = \operatorname{atan2}(\hat{y}, \hat{x})$, the real spherical harmonics without Condon-Shortley phase are defined as:

$$
N_{l}^{m} = \sqrt{\frac{2l+1}{4\pi} \frac{(l - |m|)!}{(l + |m|)!}}, \quad
Y_{l}^{m}(\hat{r}) =
\begin{cases}
\sqrt{2}\, N_{l}^{m}\, P_{l}^{|m|}(\hat{z}) \sin(|m|\phi), & m < 0, \\
N_{l}^{0}\, P_{l}^{0}(\hat{z}), & m = 0, \\
\sqrt{2}\, N_{l}^{m}\, P_{l}^{m}(\hat{z}) \cos(m\phi), & m > 0.
\end{cases}
$$

Output channels are flattened in ascending degree $l = 0, \dots, l_{\max}$ and ascending order $m = -l, \dots, l$, yielding $(l_{\max} + 1)^2$ channels per vector.

## Interface Specification

| Role | Name | Data Type | Format | Shape | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Input | `direction` | `float32` | `ND` | `[B, N, K, 3]` | 3D direction vectors (internally normalized). |
| Output | `ylm` | `float32` | `ND` | `[B, N, K, (lmax+1)^2]` | Real spherical harmonic features. |
| Attr | `lmax` | `int` | - | scalar | Maximum degree, required, $0 \le l_{\max} \le 4$. |

## Kernel Architecture (`lmax = 0..4`)

Normalization constants are computed at compile time in double-float (`ShDf`) arithmetic (`kunit_sh_df_const.h`) and folded into $k_1$-scaled Cartesian polynomial coefficients so the vector pipelines avoid trigonometric calls and eliminate pole singularities.

| Degree | Point Count Regime | Kernel Path | Core Mechanism |
| :--- | :--- | :--- | :--- |
| `lmax = 0` | `total == 1` | `SH_KPATH_L0_ONE` | Single-lane `vector_dup` + aligned B32 store |
| `lmax = 0` | `total > 1` | `SH_KPATH_L0_VEC` | Multi-core `8192`-element tiled `vector_dup` + DMA |
| `lmax = 1` | `total == 1` | `SH_KPATH_L1_ONE` | Single-point scalar UB normalization |
| `lmax = 1` | `2 <= total <= 21` | `SH_KPATH_L1_TINY21` | `vreducev2` XYZ deinterleave + `scatter_vnchwconv_b32` pack |
| `lmax = 1` | `22 <= total <= 512` | `SH_KPATH_L1_VG64` | `vgather` SoA load/pack across vector cores |
| `lmax = 1` | large | `SH_KPATH_L1_MC_UB` | Multi-core 64-point UB tiled scalar evaluation |
| `lmax = 2` | `total <= 2` | `SH_KPATH_L2_SMALL1B` | Single-block UB scalar path |
| `lmax = 2` | `3 <= total <= 21` | `SH_KPATH_L2_TINY21` | `vreducev2` + vector L2 polynomial + `vnchwconv` pack |
| `lmax = 2` | `total > 21` | `SH_KPATH_L2_MC_UB` | Multi-core 64-point UB tiled evaluation |
| `lmax = 3` | `total <= 4` | `SH_KPATH_L3_SMALL1B` | Single-block UB scalar path |
| `lmax = 3` | `5 <= total <= 21` | `SH_KPATH_L3_TINY21` | `vreducev2` + `ShVecComputeL3K1` + `vnchwconv` pack |
| `lmax = 3` | `22 <= total <= 512` | `SH_KPATH_L3_VG64` | `vgather` + `ShVecComputeL3K1` + `vnchwconv` pack |
| `lmax = 3` | large | `SH_KPATH_L3_VN_LIN_PP` | Double-buffered ping-pong `896`-point `vld_va_reg` + `vnchwconv` |
| `lmax = 4` | `total <= 8` | `SH_KPATH_L4_SMALL1B` | Single-block UB scalar path |
| `lmax = 4` | `9 <= total <= 128` | `SH_KPATH_L4_VG64` | `vgather` + `ShVecComputeL4K1` + AoS32 + `vreducev2` compress |
| `lmax = 4` | large | `SH_KPATH_L4_OVL768` | Overlapped `768`-point `vld_va_reg` 25-channel pack pipeline |

## Directory Structure

- `msopgen/spherical_harmonics_ylm_msopgen.json`: `msopgen` operator prototype specification.
- `op_host/`: Host tiling (`ShYlmTilingSpec`), shape inference, reference implementation, and ACL launch wrappers.
- `op_kernel/`: Modular Ascend C headers (`kunit_sh_*.h`) and kernel dispatcher (`spherical_harmonics_ylm_kernel.cpp`).
- `opp/`: Self-contained OPP `op_host` registration (`OP_ADD(SphericalHarmonicsYlm)`), OPP `op_kernel` entry (`spherical_harmonics_ylm`), and ACLNN smoke test (`opp/test_aclnn_spherical_harmonics_ylm.cpp`).
- `examples/`: Standalone ACLNN host API usage example.
- `tests/`: Python pytest reference suite and C++ host/kernel unit test.

## Build and Test

Run the Python reference verification suite:

```bash
python3 -m pytest tests/test_spherical_harmonics_ylm.py -q
```

Build the host library and unit tests with CMake (with `ASCEND_HOME_PATH` configured):

```bash
cmake -S . -B build -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON
cmake --build build -j
```
