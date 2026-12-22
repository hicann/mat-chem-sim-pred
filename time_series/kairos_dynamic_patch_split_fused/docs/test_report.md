# Test Report — `kairos_dynamic_patch_split_fused`

## CPU Golden Reference Verification

| Suite | Cases | Status | Notes |
| :--- | ---: | :--- | :--- |
| Deterministic analytical split | 1 | PASS | Exact odd/even split, router metadata duplication, passthrough |
| Random heterogeneous multi-shape | 4 | PASS | Bitwise match vs. vectorized `kairos_dynamic_patch_split_fused_strong` |
| Boundary & NaN preservation | 2 | PASS | IEEE-754 NaNs preserved, `size=0`, odd `size=5`, zero-stride broadcast views |
| Invalid-argument & gate checks | 8 | PASS | Rank, alignment, expert bounds, negative/overflow sizes, `output_patches` bounds |

## Historical Ascend 910B3 Precision Metrics

- `max_abs_err`: `0.0` (bitwise identical across all 5 outputs and full 50.13M Kairos checkpoint)
- `max_rel_err`: `0.0`
- `mismatch_count`: `0`
- `nan_count` (unintended): `0` (input masked NaNs preserved bitwise)
