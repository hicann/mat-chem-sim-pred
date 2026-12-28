# NeighborListPbcFixedK

Ascend C CANN operator package for periodic boundary condition (PBC) fixed-K neighbor list construction (`NeighborListPbcFixedK`).

## Functional Specification

Given batched 3D atomic coordinates `pos` and periodic simulation cells `box`, for each batch `b` and atom `i`, the operator finds all distinct neighbor atoms `j != i` whose minimum-image periodic distance `d_ij` satisfies strict inequality `d_ij < r_cut`, sorts candidates in ascending order of `(d_ij, j)`, keeps up to `K` nearest neighbors, and pads unused slots with `idx = -1` and `dist = +inf`.

### Inputs

| Name | Shape | Dtype | Format | Description |
| --- | --- | --- | --- | --- |
| `pos` | `[B, N, 3]` | `float32` | `ND` | Cartesian atomic coordinates |
| `box` | `[B, 3, 3]` | `float32` | `ND` | Periodic lattice row vectors `(a1, a2, a3)` |

### Outputs

| Name | Shape | Dtype | Format | Description |
| --- | --- | --- | --- | --- |
| `idx` | `[B, N, K]` | `int32` | `ND` | Neighbor indices sorted by `(dist, idx)`, `-1` padded |
| `dist` | `[B, N, K]` | `float32` | `ND` | Minimum-image distances, `+inf` padded |
| `num` | `[B, N]` | `int32` | `ND` | Kept neighbor count `min(real_neighbors, K)` per atom |

### Attributes

| Name | Type | Requirement | Description |
| --- | --- | --- | --- |
| `r_cut` | `float` | required | Strict cutoff radius (`r_cut > 0`) |
| `k` | `int` | required | Fixed neighbor slot capacity (`1 <= k <= 128`) |

## Execution Regimes

The tiling planner (`op_host/neighbor_list_pbc_fixed_k_tiling.h` and `opp/op_host/neighbor_list_pbc_fixed_k.cpp`) selects among 10 Ascend C device execution regimes:

0. `SingleAtomUnit`: `N <= 1`, `B == 1`, `K <= 64`
1. `SingleAtomBatch`: `N <= 1`, batched fill
2. `MicroSingleSmall`: `B == 1`, `2 <= N <= 8`
3. `MicroSingleSplit`: `B == 1`, `9 <= N <= 16`, split across AIV cores
4. `MicroBatched`: `2 <= N <= 16`, small batch per AIV core
5. `MicroLargeBatch`: `2 <= N <= 16`, strided multi-batch worker loop
6. `DirectCompactTile`: `17 <= N <= 128`, `B * N <= 128`, vectorized SIMD with `vbitsort`/`vmrgsort4` and DS exact refinement
7. `BatchSlabVector`: `17 <= N <= 128`, `B * N > 128`, multi-core batch+row-slab vectorized solver
8. `MediumTiledScan`: `129 <= N <= 2048`, Sterbenz-safe 1-vs-N vectorized chunk scan with DS exact boundary and tie resolution
9. `SpatialCellGrid`: `N > 2048`, 4-pass multi-core periodic spatial CSR cell grid with cross-core synchronization (`ffts_cross_core_sync`) and workspace allocation

## Build and Test

```bash
python3 -m pytest tests/test_neighbor_list_pbc_fixed_k.py -q
python3 tests/test_neighbor_list_pbc_fixed_k.py
```

For CANN OPP packaging, use `msopgen/neighbor_list_pbc_fixed_k_msopgen.json` together with `opp/op_host/neighbor_list_pbc_fixed_k.cpp`, `opp/op_kernel/neighbor_list_pbc_fixed_k.cpp`, and `op_kernel/`.
