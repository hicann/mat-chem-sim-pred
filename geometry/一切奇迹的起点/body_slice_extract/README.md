<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the CANN Open Software License Agreement Version 2.0. -->

# BodySliceExtract

## Overview

`BodySliceExtract` extracts batched 3D sub-volumes from a 4D tensor `x` of shape `[B, D0, D1, D2]` using per-batch `starts`, `sizes`, and `steps` descriptors. It supports `crop` (in-bounds truncation) and `pad` (constant fill for out-of-bounds coordinates) policies across `float32` and `float16` data types, with negative start wraparound and positive or negative strides.

The Ascend C AIV implementation uses a three-tier execution architecture:

1. **Tiny UB Preload Path**: Single-batch `float32` extractions up to 4 KiB output preload inputs into Unified Buffer when volume size permits, resolving indices locally before an aligned UB-to-GM writeback.
2. **Aligned Double-Buffered Block Copy Path**: Multi-core `crop` extractions with 32-byte aligned inner extents use ping-pong `TPipe`/`TBuf` transfers via full-plane or strided-strip `DataCopy` pipelines, automatically falling back per batch when non-unit strides appear.
3. **General Row Gather Path**: Handles arbitrary shapes, unaligned widths, `pad` fill regions, `float16` payloads, and arbitrary signed strides with cache-line-aware GM reads and exact-width UB stores.

## Tensor Contract

| Port | Role | Shape | Data Type | Format |
| :--- | :--- | :--- | :--- | :--- |
| `x` | Input | `[B, D0, D1, D2]` | `float32`, `float16` | `ND` |
| `starts` | Input | `[B, 3]` | `int32` | `ND` |
| `sizes` | Input | `[B, 3]` | `int32` | `ND` |
| `steps` | Input | `[B, 3]` | `int32` | `ND` |
| `y` | Output | `[B, S0, S1, S2]` | Matches `x` | `ND` |

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `mode` | `string` | Boundary policy: `"crop"` or `"pad"`. |
| `pad_value` | `float` | Fill value used for out-of-bounds positions when `mode == "pad"`. |

## Build & Verification

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B1 -DBUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 -m pytest tests/test_body_slice_extract.py -q
```

To package as a CANN custom OPP installer from the repository root:

```bash
bash scripts/package_opp.sh --soc=Ascend910B1 geometry/body_slice_extract
```
