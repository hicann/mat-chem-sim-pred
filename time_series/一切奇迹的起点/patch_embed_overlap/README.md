# PatchEmbedOverlap Operator

Developed by team **一切奇迹的起点** for the CANN Ascend C operator suite (`time_series/patch_embed_overlap`).

## Overview

`PatchEmbedOverlap` extracts fixed-length sliding windows (patches) along the temporal axis of a 3-D multivariate time-series tensor `x` of shape `(B, C, L)` and produces:

- `z`: float32 tensor of shape `(B, C, P, patch_len)` containing the extracted overlapping or non-overlapping patches.
- `pad_mask`: int8 tensor of shape `(B, C, P)` where `1` indicates an unpadded window and `0` indicates a short-sequence padded window.

## Mathematical Specification

Given `x` of shape `(B, C, L)` (`float32`), integer attributes `patch_len > 0`, `stride > 0`, and string attribute `pad` (`"zero"` or `"last"`):

1. **Short-sequence padding (`L < patch_len`)**:
   - `P = 1`, `pad_mask[b, c, 0] = 0`.
   - For `0 <= d < L`: `z[b, c, 0, d] = x[b, c, d]`.
   - For `L <= d < patch_len`: `z[b, c, 0, d] = 0.0f` when `pad == "zero"`, or `x[b, c, L - 1]` when `pad == "last"`.
2. **Standard windowing (`L >= patch_len`)**:
   - `P = (L - patch_len) / stride + 1`, `pad_mask[b, c, p] = 1`.
   - For `0 <= p < P` and `0 <= d < patch_len`: `z[b, c, p, d] = x[b, c, p * stride + d]`.
   - Trailing elements beyond `(P - 1) * stride + patch_len` are discarded.

## Ascend C Multi-Route Execution Architecture

Host tiling selects the optimal Davinci C220 AIV execution route based on geometry and alignment:

| Route ID | Name | Target Regime |
| --- | --- | --- |
| 1 | `copy_tiny` | Contiguous `stride == patch_len`, `L % patch_len == 0`, small payload (`<= 2048` words) |
| 2 | `pad_tiny` | Single-row short-sequence pad (`B*C == 1`, `L < patch_len <= 64`) |
| 3 | `gather_micro` | Even `patch_len`, ultra-small `vgather` payload (`<= 64` output words) |
| 4 | `gather_small` | Even `patch_len`, 8-word-aligned `row_out`, small 2-core `vgather` with doubled index table |
| 5 | `copy_quad4` | Contiguous non-overlapping copy across 4 AIV cores (`<= 16384` words) |
| 6 | `ring_cyc` | 8-word-aligned `(L, patch_len, stride)` cyclic multi-buffer UB ring with pipelined `vcopy` |
| 7 | `bal2w` | 8-word-aligned medium/long sequences balanced across all AIV cores in 2 waves |
| 8 | `phase_vred` | `patch_len % 8 == 0`, `stride < patch_len`, `L <= 128` using phase bitmasks + `vreducev2` + `vcopy` |
| 9 | `fallback` | General arbitrary-shape copy (mode 2), short-sequence pad (mode 1), and strided patch copy (mode 0) |

## Package Layout

- `msopgen/patch_embed_overlap_msopgen.json`: `msopgen` operator prototype specification.
- `op_host/`: POD tiling definitions, host validation and route planning, ACL direct-launch wrapper, and `OpDef` registration.
- `op_kernel/`: Modular Ascend C vector kernel headers (`kunit_pe_*.h`) and kernel dispatcher (`patch_embed_overlap_kernel.cpp`).
- `opp/`: Self-contained CANN OPP host tiling, kernel entry, and `aclnnPatchEmbedOverlap` smoke test.
- `examples/`: Standalone direct-launch ACL example.
- `tests/`: NumPy pytest suite and C++ unit tests.

## Build and Verification

```bash
python3 -m pytest tests/test_patch_embed_overlap.py -v
```

For CANN OPP packaging, generate the project with `msopgen gen -i msopgen/patch_embed_overlap_msopgen.json -c ai_core-Ascend910B -lan cpp -out <out_dir>`, place the `opp/` and `op_kernel/` sources into the generated tree, build, and run `opp/test_aclnn_patch_embed_overlap.cpp`.
