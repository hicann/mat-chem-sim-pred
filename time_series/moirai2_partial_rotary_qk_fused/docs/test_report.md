# Test Report — `moirai2_partial_rotary_qk_fused`

## CPU Golden Reference & Host ABI Verification

| Suite | Cases | Status | Notes |
| :--- | ---: | :--- | :--- |
| Deterministic analytical cases | 2 | PASS | 90-degree rotation + tail passthrough + asymmetric cos/sin pairs |
| Random multi-shape & strong baseline | 5 | PASS | 4 shapes + batch independence + zero-stride `broadcast_to` `sequence_id` |
| Boundary cases | 1 | PASS | Full-width `R == D == 8`, `B=H=L=1`, `T=1` |
| Invalid-argument & gate checks | 9 | PASS | Rank, shape mismatch, alignment, `R > D`, out-of-range IDs, NaN gate |

## Historical Ascend 910B3 Precision Metrics

- `max_abs_err`: `0.0`
- `max_rel_err`: `0.0`
- `mismatch_count` (`atol = 1e-5`): `0`
- `nan_count`: `0`
