# Algorithm — `KairosPatchMetadataExpandFused`

## Mathematical Definition

Given per-level Kairos adaptive patching metadata for `B` time-series sequences and `P_in` input patches:

- `parent_mapping`: INT64 `[B, P_in]`
- `position_mapping`: INT64 `[B, P_in, 2]`, storing `[start, end]` intervals within the root patch
- `routing_levels`: INT64 `[B, P_in]`
- `to_divide`: UINT8 `[B, P_in]` (`0` = keep undivided, non-zero = bisect interval)
- Output patch capacity `P_out` satisfying `P_in + max_b sum_p (to_divide[b, p] != 0) <= P_out <= min(2 * P_in, 512)`

For each batch `b in [0, B)`:

1. **Default Padding Initialization**:

   ```text
   output_parent[b, 0 : P_out]      = -1
   output_routing[b, 0 : P_out]     = -1
   output_position[b, 0 : P_out, :] = [0, 0]
   ```

2. **Sequential Prefix Compaction (`p = 0 .. P_in - 1`, starting at `dst = 0`)**:
   Let `par = parent_mapping[b, p]`, `[s, e] = position_mapping[b, p]`, `r = routing_levels[b, p]`.
   - If `to_divide[b, p] != 0`:
     Let `m = floor((s + e) / 2) = (s >> 1) + (e >> 1) + (s & e & 1)` (overflow-free exact signed floor midpoint).

     ```text
     output_parent[b, dst]     = par,  output_position[b, dst]     = [s, m],  output_routing[b, dst]     = r
     output_parent[b, dst + 1] = par,  output_position[b, dst + 1] = [m, e],  output_routing[b, dst + 1] = r
     dst += 2
     ```

   - Else (`to_divide[b, p] == 0`):

     ```text
     output_parent[b, dst] = par,  output_position[b, dst] = [s, e],  output_routing[b, dst] = r
     dst += 1
     ```

## Contiguous Storage Contract (Zero-Stride View Safety)

In upstream Kairos (`modeling_kairos._create_initial_setup`), initial `parent_mapping` is constructed via `torch.arange(P_in).unsqueeze(0).expand(B, -1)`, producing a zero-stride view (`stride = (0, 1)`). Direct C/ACL pointer kernels operate on dense row-major GM buffers; callers and Python adapters (`DirectKairosPatchMetadataExpandFused` and `reference.py`) MUST materialize contiguous storage (`.contiguous()` / `np.ascontiguousarray`) prior to pointer extraction.

## Boundary Conditions

- `1 <= B <= 4096`, `1 <= P_in <= 256`, `P_in <= P_out <= min(2 * P_in, 512)`
- `B * P_out * 2 <= INT32_MAX`

## NPU Implementation Strategy

- Parallelizes across batch `b` (`GetBlockIdx()` grid-stride loop).
- Stages `output_parent`, `output_position`, and `output_routing` rows in 32B-aligned UB (`16 KB` total UB `<= 140 KB`) and flushes each batch row via byte-masked MTE3 `DataCopyPad`, eliminating GM scalar dcache line-sharing hazards and supporting arbitrary `P_out` without alignment restrictions.

## Precision Threshold Declaration

- Bitwise exact INT64 outputs (`max_abs_diff = 0.0`, enforced gate `<= 1e-5`).
