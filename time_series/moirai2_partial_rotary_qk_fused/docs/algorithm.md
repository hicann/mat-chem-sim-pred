# Algorithm — `Moirai2PartialRotaryQkFused`

## Mathematical Definition

Given FP32 attention tensors `query, key` of shape `[B, H, L, D]`, FP32 trigonometric tables `cosine, sine` of shape `[T, R]` (`8 <= R <= D`, `R % 8 == 0`, `D % 8 == 0`), and INT64 token position indices `sequence_id` of shape `[B, L]` with `0 <= sequence_id[b, l] < T`:

For every batch `b in [0, B)`, head `h in [0, H)`, and token `l in [0, L)`, let `pos = sequence_id[b, l]`.

1. **Partial Adjacent-Pair Rotation (`0 <= 2p < R`)**:

   ```text
   q_out[b, h, l, 2p]     = cosine[pos, 2p]     * query[b, h, l, 2p] - sine[pos, 2p]     * query[b, h, l, 2p + 1]
   q_out[b, h, l, 2p + 1] = cosine[pos, 2p + 1] * query[b, h, l, 2p + 1] + sine[pos, 2p + 1] * query[b, h, l, 2p]

   k_out[b, h, l, 2p]     = cosine[pos, 2p]     * key[b, h, l, 2p]   - sine[pos, 2p]     * key[b, h, l, 2p + 1]
   k_out[b, h, l, 2p + 1] = cosine[pos, 2p + 1] * key[b, h, l, 2p + 1]   + sine[pos, 2p + 1] * key[b, h, l, 2p]
   ```

2. **Pass-Through Tail Channels (`R <= d < D`)**:

   ```text
   q_out[b, h, l, d] = query[b, h, l, d]
   k_out[b, h, l, d] = key[b, h, l, d]
   ```

The operator does not assume `cosine[pos, 2p] == cosine[pos, 2p + 1]`; arbitrary per-channel table entries are supported.

## Boundary Conditions & Preconditions

- `1 <= B <= 65536`, `1 <= H <= 256`, `1 <= L <= 4096`, `B * H * L * D <= INT32_MAX`
- `8 <= D <= 256` with `D % 8 == 0`
- `8 <= R <= D` with `R % 8 == 0`
- `1 <= T <= 65536`
- Caller precondition: `0 <= sequence_id[b, l] < T` (defensively clamped to `[0, T - 1]` inside the device kernel to prevent out-of-bounds GM reads without host-device sync).

## NPU Vectorization & UB Tiling Strategy

- **Sequence-Tiled UB Execution (`kMaxTileSeq = 8`)**: Tiles `L` in chunks of up to 8 tokens so UB footprint is bounded at `104 KB` (`<= 140 KB` budget) across arbitrary sequence lengths up to `L = 4096` and `D = 256`.
- **Gather-Vectorized Pair Rotation**: Precomputes byte-offset gather tables once per AI Core (`valEvenOff`, `valOddOff`, `tblEvenOff`, `tblOddOff`, `interleaveOff`), executes hardware `Gather` + `Mul` + `Sub`/`Add` + interleaved `Gather`, and writes rotated prefixes back via 32B-aligned `Adds` without touching tail channels `[R, D)`.
- **Adaptive Grid Mapping**: Reuses trigonometric gathers across all `H` heads per batch when `B >= 16`; parallelizes across `B * H` head groups for small batches (`B < 16`).

## Precision Threshold Declaration

- Maximum absolute error vs. `reference/reference.py`: `max_abs_diff <= 1e-5` (measured `0.0` on Ascend 910B3).
