# Test Report — `kairos_patch_metadata_expand_fused`

## CPU Golden Reference Verification

| Suite | Cases | Status | Notes |
| :--- | ---: | :--- | :--- |
| Deterministic analytical expansion | 1 | PASS | Parent, `[start, mid]` / `[mid, end]` intervals, routing, `-1` tail pad |
| Random heterogeneous multi-shape | 4 | PASS | Bitwise match vs. vectorized `kairos_patch_metadata_expand_fused_strong` |
| Boundary & zero-stride view safety | 2 | PASS | Zero-stride `broadcast_to` parent regression, odd/negative/`2^60` midpoints |
| Invalid-argument & gate checks | 7 | PASS | Rank, shape mismatch, float dtype rejection, `output_patches` bounds, gate |

## Historical Ascend 910B3 Precision Metrics

- `max_abs_err`: `0` (bitwise identical INT64 metadata and bitwise identical 50.13M Kairos forecast)
- `max_rel_err`: `0`
- `mismatch_count`: `0`
- `nan_count`: `0`
