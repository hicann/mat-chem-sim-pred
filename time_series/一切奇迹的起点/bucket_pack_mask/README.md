# BucketPackMask Ascend C Operator

Maintained by team **一切奇迹的起点**.

## Overview

`BucketPackMask` packs a batch of variable-length time-series sequences stored in a ragged 2D tensor into fixed-capacity length buckets, while generating a valid-row mask, per-sequence inverse start indices, and per-bucket occupancy counts.

Given:

- `seqs`: `[N, C]` (`float32` or `float16`), concatenation of `B` sequences of lengths `L_b = offsets[b + 1] - offsets[b]` (`N = sum(L_b)`).
- `offsets`: `[B + 1]` (`int32`), monotonic prefix-sum row offsets (`offsets[0] == 0`, `offsets[B] == N`).
- `boundaries`: attribute `list_int` of length `K` (`1 <= K <= 64`), strictly increasing upper length bounds per bucket.
- `pad_value`: attribute `float`, fill value for unused rows in each bucket.

For each sequence `b` in `[0, B)`:

1. If `L_b == 0` or `L_b > boundaries[K - 1]`, the sequence is dropped (`inverse[b] = -1`).
2. Otherwise, it is assigned to the smallest bucket index `k` such that `L_b <= boundaries[k]`.
3. Non-empty buckets are compacted in ascending index order into `G` active groups (`0 <= G <= K`).
4. Each group `g` accumulates `caps[g]` rows in original batch order; the common bucket capacity is `cap = max_g caps[g]` (or `0` when `G == 0`).
5. Outputs:
   - `packed`: `[G, cap, C]` (same dtype as `seqs`), packed sequences padded with `pad_value`.
   - `mask`: `[G, cap]` (`int8`), `1` for valid rows and `0` for padding rows.
   - `inverse`: `[B]` (`int32`), flat start index `g * cap + row_start` for kept sequences, `-1` for dropped/empty sequences.
   - `caps`: `[G]` (`int32`), valid row count per active group.

## Multi-Route Ascend C Architecture

The device implementation in `op_kernel/kunit_bp_*.h` dispatches across specialized vector routes according to batch geometry, bucket count, dtype, and alignment:

| Route | Target Workload | Key Hardware Mechanism |
| --- | --- | --- |
| `kZeroTiny` / `kZeroWide` | `G == 0` (all-empty or all-dropped) | Vectorized `-1` fill of `inverse` across 1 or multiple AIV cores |
| `kIdentCompact` | Single full group (`G == 1, cap == N <= 64`), compact bytes | Parallel data copy + 64-bit unrolled offset scan + fast mask bit-expansion |
| `kStream52K` | Large single-group streaming (`>= grid * 52 KB`, 32B aligned) | Multi-core 3-buffer 52 KB UB ring pipeline overlapping MTE2/MTE3 with mask/inverse generation |
| `kDropOneMix` | Single active group with dropped sequences (`<= 256 B` output) | In-UB `vgather` compaction with parallel metadata worker |
| `kDualU32` / `kDualF16` | Two active buckets (`G == 2, K == 2, cap <= 16`, `<= 256 B` output) | Templated `BpGatherEmitter<false/true>` UB scatter + `BpMaskCodec::StoreMask32` |
| `kQuadU32` | Up to 4 active buckets (`G == K <= 4, G * cap <= 64`) | 64-element sliding `vgather` slices + 64-bit mask expansion |
| `kUniversal` | General fallback (arbitrary `K <= 64`, `C`, `N`, `float32`/`float16`) | Two-pass tiled offset scan + aligned DMA (`32B/4B/2B/1B`) + multi-core group sharding |

## Directory Structure

```text
bucket_pack_mask/
├── CMakeLists.txt
├── README.md
├── msopgen/bucket_pack_mask_msopgen.json
├── op_host/
│   ├── bucket_pack_mask_tiling.h
│   ├── bucket_pack_mask_host.h
│   ├── bucket_pack_mask_host.cpp
│   └── bucket_pack_mask_def.cpp
├── op_kernel/
│   ├── kunit_bp_types.h
│   ├── kunit_bp_codec.h
│   ├── kunit_bp_zero.h
│   ├── kunit_bp_compact.h
│   ├── kunit_bp_dual.h
│   ├── kunit_bp_drop.h
│   ├── kunit_bp_quad.h
│   ├── kunit_bp_stream.h
│   ├── kunit_bp_universal.h
│   ├── kunit_bp_dispatch.h
│   └── bucket_pack_mask_kernel.cpp
├── opp/
│   ├── op_host/bucket_pack_mask.cpp
│   ├── op_kernel/bucket_pack_mask.cpp
│   └── test_aclnn_bucket_pack_mask.cpp
├── examples/
│   ├── CMakeLists.txt
│   └── test_aclnn_bucket_pack_mask.cpp
└── tests/
    ├── CMakeLists.txt
    ├── test_bucket_pack_mask.py
    └── ut/op_kernel/test_bucket_pack_mask.cpp
```

## Build and Verification

### Python Reference & Unit Tests

```bash
python3 -m pytest tests/test_bucket_pack_mask.py -v
```

### Ascend C Direct-Launch Build (CANN Environment)

```bash
cmake -B build -DSOC_VERSION=Ascend910B1 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
```

### OPP Integration

Package with `msopgen` using `msopgen/bucket_pack_mask_msopgen.json`, populate `opp/op_host/` and `opp/op_kernel/`, build and install the custom OPP, then run `opp/test_aclnn_bucket_pack_mask.cpp`.
