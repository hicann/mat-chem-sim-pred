# Algorithm — `KairosDynamicPatchSplitFused`

## Mathematical Definition

In Kairos adaptive multi-granularity patching, an MoE information-density router decides per batch `b in [0, B)` and patch `p in [0, P_in)` whether patch `(b, p)` requires finer temporal resolution (`to_divide[b, p] != 0`). Given:

- `x, mask`: FP32 `[B, P_in, S]`
- `size`: INT64 `[B, P_in]`, with `0 <= size[b, p] <= S`
- `weights`: FP32 `[B, P_in, E]`
- `indices`: INT64 `[B, P_in, E]`
- `to_divide`: UINT8 `[B, P_in]`
- Output patch capacity `P_out` satisfying `P_in + max_b sum_p (to_divide[b, p] != 0) <= P_out <= 2 * P_in`

For each sample `b`, initialize `dst = 0` and scan `p = 0 .. P_in - 1`:

1. **Divided Patch (`to_divide[b, p] != 0`)**:
   Let `s = size[b, p]`, `s_0 = floor(s / 2)`, `s_1 = s - s_0`.
   - First child at `(b, dst)`:
     - `x_output[b, dst, 0 : s_0] = x[b, p, 0 : s_0]`, zero-padded on `[s_0 : S)`
     - `mask_output[b, dst, 0 : s_0] = mask[b, p, 0 : s_0]`, zero-padded on `[s_0 : S)`
     - `size_output[b, dst] = s_0`, `weights_output[b, dst] = weights[b, p]`, `indices_output[b, dst] = indices[b, p]`
   - Second child at `(b, dst + 1)`:
     - `x_output[b, dst + 1, 0 : s_1] = x[b, p, s_0 : s]`, zero-padded on `[s_1 : S)`
     - `mask_output[b, dst + 1, 0 : s_1] = mask[b, p, s_0 : s]`, zero-padded on `[s_1 : S)`
     - `size_output[b, dst + 1] = s_1`, `weights_output[b, dst + 1] = weights[b, p]`, `indices_output[b, dst + 1] = indices[b, p]`
   - `dst += 2`

2. **Undivided Patch (`to_divide[b, p] == 0`)**:
   - Copy `x[b, p]`, `mask[b, p]`, `size[b, p]`, `weights[b, p]`, `indices[b, p]` verbatim to `(b, dst)` and advance `dst += 1`.

3. **Heterogeneous Batch Tail Padding (`dst < P_out`)**:
   - Zero-fill `x_output`, `mask_output`, `size_output`, `weights_output`, and `indices_output` for remaining slots `[dst, P_out)`.

## Boundary Conditions

- `1 <= B <= 4096`, `1 <= P_in <= 512`, `P_in <= P_out <= 2 * P_in`
- `8 <= S <= 256` with `S % 8 == 0` (Kairos default `S = 128`)
- `1 <= E <= 8` (Kairos default `E = 3`)
- `B * P_out * S <= INT32_MAX`
- Preserves IEEE-754 NaN bit patterns in unobserved context positions without floating-point arithmetic mutation.

## NPU Implementation Strategy

- Parallelizes across batch `b` via `GetBlockIdx()` grid-stride scheduling.
- Streams each `[S]` patch and mask row into 32B-aligned UB (`4.125 KB` total UB `<= 140 KB`), performs zero-fill + prefix/suffix compaction in UB, and emits unaligned scalar/router metadata (`size_output`, `weights_output`, `indices_output`) via byte-accurate `DataCopyPad` to avoid GM cache-line sharing hazards.

## Precision Threshold Declaration

- Bitwise exact (`max_abs_diff = 0.0`, enforced gate `<= 1e-5`).
